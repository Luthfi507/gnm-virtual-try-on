/**
 * Loads, normalizes, and manages multiple 3D accessories (.obj + .mtl/textures, .glb, .gltf, .stl, .ply)
 * attached to the face-centered head coordinate frame.
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MTLLoader } from 'three/examples/jsm/loaders/MTLLoader.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';

export interface ObjTransform {
  position: [number, number, number];
  rotationDeg: [number, number, number];
  scale: number;
}

export interface AttachedObjItem {
  id: string;
  name: string;
  source: string;
  visible: boolean;
  tintColor: string;
  useTint: boolean;
  transform: ObjTransform;
  defaultTransform: ObjTransform;
  group: THREE.Group;
}

export interface ObjPresetSpec {
  id: string;
  name: string;
  objUrl: string;
  mtlUrl: string;
  defaultTransform: ObjTransform;
}

export const OBJ_PRESETS: ObjPresetSpec[] = [
  {
    id: 'round_glasses',
    name: 'Round Glasses',
    objUrl: 'assets/objects/round_glasses.obj',
    mtlUrl: 'assets/objects/round_glasses.mtl',
    defaultTransform: { position: [0, 0.032, 0.036], rotationDeg: [0, 0, 0], scale: 1.0 },
  },
  {
    id: 'cyber_visor',
    name: 'Cyber Visor',
    objUrl: 'assets/objects/cyber_visor.obj',
    mtlUrl: 'assets/objects/cyber_visor.mtl',
    defaultTransform: { position: [0, 0.034, 0.036], rotationDeg: [0, 0, 0], scale: 1.0 },
  },
  {
    id: 'royal_crown',
    name: 'Royal Crown',
    objUrl: 'assets/objects/royal_crown.obj',
    mtlUrl: 'assets/objects/royal_crown.mtl',
    defaultTransform: { position: [0, 0.132, -0.024], rotationDeg: [-5, 0, 0], scale: 1.0 },
  },
  {
    id: 'top_hat',
    name: 'Top Hat',
    objUrl: 'assets/objects/top_hat.obj',
    mtlUrl: 'assets/objects/top_hat.mtl',
    defaultTransform: { position: [0, 0.135, -0.030], rotationDeg: [-6, 0, 0], scale: 1.0 },
  },
  {
    id: 'cat_ears',
    name: 'Cat Ears',
    objUrl: 'assets/objects/cat_ears.obj',
    mtlUrl: 'assets/objects/cat_ears.mtl',
    defaultTransform: { position: [0, 0.072, -0.022], rotationDeg: [0, 0, 0], scale: 1.0 },
  },
];

const MODEL_EXT_RE = /\.(obj|glb|gltf|stl|ply)$/i;

function cloneTransform(t: ObjTransform): ObjTransform {
  return {
    position: [...t.position],
    rotationDeg: [...t.rotationDeg],
    scale: t.scale,
  };
}

function normalizeObjectToHeadScale(object: THREE.Object3D, targetExtent = 0.16): THREE.Group {
  object.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(object);
  const wrapper = new THREE.Group();
  wrapper.add(object);
  if (box.isEmpty()) return wrapper;

  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 1e-5);
  const scale = targetExtent / maxDim;

  object.position.sub(center).multiplyScalar(scale);
  object.scale.multiplyScalar(scale);
  return wrapper;
}

function ensureCleanMaterials(root: THREE.Object3D): void {
  root.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return;
    if (!child.geometry.attributes.normal) child.geometry.computeVertexNormals();
    child.renderOrder = 2;

    const mats = Array.isArray(child.material) ? child.material : [child.material];
    const upgraded = mats.map((mat) => {
      if (!mat) {
        return new THREE.MeshStandardMaterial({ color: 0xcfd8dc, roughness: 0.4, metalness: 0.2, side: THREE.DoubleSide });
      }
      if (mat instanceof THREE.MeshPhongMaterial) {
        const std = new THREE.MeshStandardMaterial({
          color: mat.color.clone(),
          map: mat.map,
          roughness: 0.35,
          metalness: Math.min(0.85, (mat.specular.r + mat.specular.g + mat.specular.b) / 3),
          transparent: mat.transparent,
          opacity: mat.opacity,
          side: THREE.DoubleSide,
        });
        mat.dispose();
        return std;
      }
      mat.side = THREE.DoubleSide;
      return mat;
    });
    child.material = Array.isArray(child.material) ? upgraded : upgraded[0];
  });
}

function findMatchingMtl(objFile: File, objText: string, fileMap: Map<string, File>): File | undefined {
  const mtlMatch = objText.match(/^\s*mtllib\s+(.+)$/im);
  if (mtlMatch) {
    const refName = mtlMatch[1].trim().split(/[\\/]/).pop()?.toLowerCase();
    if (refName && fileMap.has(refName)) return fileMap.get(refName);
  }
  const stemMtl = `${objFile.name.replace(/\.obj$/i, '').toLowerCase()}.mtl`;
  if (fileMap.has(stemMtl)) return fileMap.get(stemMtl);

  for (const [name, file] of fileMap.entries()) {
    if (name.endsWith('.mtl')) return file;
  }
  return undefined;
}

export class ObjAccessoryManager {
  readonly root = new THREE.Group();
  readonly items: AttachedObjItem[] = [];
  private nextId = 1;

  async addPreset(preset: ObjPresetSpec): Promise<AttachedObjItem> {
    const mtlLoader = new MTLLoader();
    const materials = await mtlLoader.loadAsync(preset.mtlUrl);
    materials.preload();

    const objLoader = new OBJLoader();
    objLoader.setMaterials(materials);
    const mesh = await objLoader.loadAsync(preset.objUrl);
    ensureCleanMaterials(mesh);

    return this.registerItem(preset.name, `preset:${preset.id}`, mesh, preset.defaultTransform);
  }

  addProceduralGlasses(): AttachedObjItem {
    const group = new THREE.Group();
    const width = 0.145;
    const lensR = width * 0.21;
    const bridgeW = width * 0.14;
    const templeLen = width * 0.85;
    const frameMat = new THREE.MeshStandardMaterial({
      color: 0x1e222b,
      roughness: 0.35,
      metalness: 0.45,
      side: THREE.DoubleSide,
    });

    for (const sign of [-1, 1]) {
      const rim = new THREE.Mesh(new THREE.TorusGeometry(lensR, 0.0038, 14, 36), frameMat.clone());
      rim.position.set(sign * (lensR + bridgeW / 2), 0, 0);
      group.add(rim);

      const temple = new THREE.Mesh(new THREE.BoxGeometry(0.0045, 0.0055, templeLen), frameMat.clone());
      temple.position.set(sign * (2 * lensR + bridgeW / 2), 0.004, -templeLen / 2);
      group.add(temple);
    }

    const bridge = new THREE.Mesh(new THREE.BoxGeometry(bridgeW + 0.004, 0.0045, 0.0045), frameMat);
    bridge.position.set(0, 0.004, 0);
    group.add(bridge);
    ensureCleanMaterials(group);

    return this.registerItem(
      'Procedural Glasses',
      'preset:procedural_glasses',
      group,
      { position: [0, 0.032, 0.038], rotationDeg: [0, 0, 0], scale: 1.0 },
    );
  }

  async addFromUrl(rawUrl: string): Promise<AttachedObjItem> {
    const url = rawUrl.trim();
    if (!url) throw new Error('Masukkan URL file 3D terlebih dahulu.');
    const cleanPath = url.split('?')[0].split('#')[0];
    const ext = cleanPath.split('.').pop()?.toLowerCase() ?? '';
    const baseName = cleanPath.split('/').pop() || 'Remote Model';

    let loaded: THREE.Object3D;
    if (ext === 'obj') {
      const objLoader = new OBJLoader();
      const mtlUrl = url.replace(/\.obj(\?.*)?$/i, '.mtl$1');
      try {
        const res = await fetch(mtlUrl);
        if (res.ok) {
          const mtlText = await res.text();
          const mtlLoader = new MTLLoader();
          const baseDir = cleanPath.slice(0, cleanPath.lastIndexOf('/') + 1);
          const mats = mtlLoader.parse(mtlText, baseDir);
          mats.preload();
          objLoader.setMaterials(mats);
        }
      } catch {
        // Optional .mtl may not exist for remote .obj
      }
      loaded = await objLoader.loadAsync(url);
    } else if (ext === 'glb' || ext === 'gltf') {
      const gltf = await new GLTFLoader().loadAsync(url);
      loaded = gltf.scene;
    } else if (ext === 'stl') {
      const geo = await new STLLoader().loadAsync(url);
      loaded = new THREE.Mesh(
        geo,
        new THREE.MeshStandardMaterial({ color: 0xcfd8dc, roughness: 0.4, metalness: 0.25 }),
      );
    } else if (ext === 'ply') {
      const geo = await new PLYLoader().loadAsync(url);
      const hasColor = Boolean(geo.attributes.color);
      loaded = new THREE.Mesh(
        geo,
        new THREE.MeshStandardMaterial({
          color: hasColor ? 0xffffff : 0xcfd8dc,
          vertexColors: hasColor,
          roughness: 0.45,
          metalness: 0.15,
        }),
      );
    } else {
      throw new Error(`Format URL tidak didukung (.${ext || '?'}). Gunakan .obj, .glb, .gltf, .stl, atau .ply.`);
    }

    const normalized = normalizeObjectToHeadScale(loaded, 0.16);
    ensureCleanMaterials(normalized);
    return this.registerItem(
      baseName.replace(MODEL_EXT_RE, ''),
      `url:${url}`,
      normalized,
      { position: [0, 0.03, 0.04], rotationDeg: [0, 0, 0], scale: 1.0 },
    );
  }

  async addFromFiles(files: FileList | File[]): Promise<AttachedObjItem[]> {
    const fileArray = Array.from(files);
    const modelFiles = fileArray.filter((f) => MODEL_EXT_RE.test(f.name));
    if (modelFiles.length === 0) {
      throw new Error('Pilih minimal satu file 3D (.obj, .glb, .gltf, .stl, atau .ply).');
    }

    const fileMap = new Map<string, File>();
    const blobUrls = new Map<string, string>();
    for (const file of fileArray) {
      const lower = file.name.toLowerCase();
      fileMap.set(lower, file);
      blobUrls.set(lower, URL.createObjectURL(file));
    }

    let pendingLoads = 0;
    let allParsed = false;
    const maybeRevoke = () => {
      if (allParsed && pendingLoads <= 0) {
        setTimeout(() => {
          for (const url of blobUrls.values()) URL.revokeObjectURL(url);
        }, 1500);
      }
    };

    const manager = new THREE.LoadingManager();
    manager.onStart = () => {
      pendingLoads++;
    };
    manager.onLoad = () => {
      pendingLoads = 0;
      maybeRevoke();
    };
    manager.setURLModifier((url) => {
      const base = url.split('/').pop()?.split('\\').pop()?.toLowerCase() ?? '';
      return blobUrls.get(base) ?? url;
    });

    const added: AttachedObjItem[] = [];
    for (const file of modelFiles) {
      const lower = file.name.toLowerCase();
      let loaded: THREE.Object3D;

      if (lower.endsWith('.obj')) {
        const objText = await file.text();
        const objLoader = new OBJLoader(manager);
        const mtlFile = findMatchingMtl(file, objText, fileMap);
        if (mtlFile) {
          const mtlLoader = new MTLLoader(manager);
          const mats = mtlLoader.parse(await mtlFile.text(), '');
          mats.preload();
          objLoader.setMaterials(mats);
        }
        loaded = objLoader.parse(objText);
      } else if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
        const buffer = await file.arrayBuffer();
        const gltf = await new GLTFLoader(manager).parseAsync(buffer, '');
        loaded = gltf.scene;
      } else if (lower.endsWith('.stl')) {
        const buffer = await file.arrayBuffer();
        const geo = new STLLoader().parse(buffer);
        loaded = new THREE.Mesh(
          geo,
          new THREE.MeshStandardMaterial({ color: 0xcfd8dc, roughness: 0.4, metalness: 0.25 }),
        );
      } else {
        const buffer = await file.arrayBuffer();
        const geo = new PLYLoader().parse(buffer);
        const hasColor = Boolean(geo.attributes.color);
        loaded = new THREE.Mesh(
          geo,
          new THREE.MeshStandardMaterial({
            color: hasColor ? 0xffffff : 0xcfd8dc,
            vertexColors: hasColor,
            roughness: 0.45,
            metalness: 0.15,
          }),
        );
      }

      const normalized = normalizeObjectToHeadScale(loaded, 0.16);
      ensureCleanMaterials(normalized);

      const cleanName = file.name.replace(MODEL_EXT_RE, '');
      const item = this.registerItem(
        cleanName,
        `upload:${file.name}`,
        normalized,
        { position: [0, 0.03, 0.04], rotationDeg: [0, 0, 0], scale: 1.0 },
      );
      added.push(item);
    }

    allParsed = true;
    maybeRevoke();
    return added;
  }

  private registerItem(
    name: string,
    source: string,
    object: THREE.Object3D,
    defaultTransform: ObjTransform,
  ): AttachedObjItem {
    const group = new THREE.Group();
    group.add(object);
    this.root.add(group);

    const id = `obj-${this.nextId++}`;
    group.userData.itemId = id;

    const item: AttachedObjItem = {
      id,
      name,
      source,
      visible: true,
      tintColor: '#54c4a7',
      useTint: false,
      transform: cloneTransform(defaultTransform),
      defaultTransform: cloneTransform(defaultTransform),
      group,
    };
    this.applyTransform(item);
    this.items.push(item);
    return item;
  }

  findItemByObject(object: THREE.Object3D): AttachedObjItem | undefined {
    let curr: THREE.Object3D | null = object;
    while (curr && curr !== this.root) {
      const id = curr.userData.itemId as string | undefined;
      if (id) return this.items.find((x) => x.id === id);
      curr = curr.parent;
    }
    return undefined;
  }

  syncFromGroup(item: AttachedObjItem, enforceUniformScale = false): void {
    const { position, rotation, scale } = item.group;
    item.transform.position = [
      THREE.MathUtils.clamp(position.x, -0.35, 0.35),
      THREE.MathUtils.clamp(position.y, -0.35, 0.35),
      THREE.MathUtils.clamp(position.z, -0.35, 0.35),
    ];
    position.set(item.transform.position[0], item.transform.position[1], item.transform.position[2]);

    item.transform.rotationDeg = [
      THREE.MathUtils.radToDeg(rotation.x),
      THREE.MathUtils.radToDeg(rotation.y),
      THREE.MathUtils.radToDeg(rotation.z),
    ];

    let nextScale: number;
    if (enforceUniformScale) {
      const prev = item.transform.scale;
      const dx = Math.abs(scale.x - prev);
      const dy = Math.abs(scale.y - prev);
      const dz = Math.abs(scale.z - prev);
      const dominant = dx >= dy && dx >= dz ? scale.x : dy >= dz ? scale.y : scale.z;
      nextScale = THREE.MathUtils.clamp(dominant, 0.15, 2.8);
      scale.setScalar(nextScale);
    } else {
      nextScale = THREE.MathUtils.clamp((scale.x + scale.y + scale.z) / 3, 0.15, 2.8);
    }
    item.transform.scale = nextScale;
  }

  applyTransform(item: AttachedObjItem): void {
    const { position, rotationDeg, scale } = item.transform;
    item.group.position.set(position[0], position[1], position[2]);
    item.group.rotation.set(
      THREE.MathUtils.degToRad(rotationDeg[0]),
      THREE.MathUtils.degToRad(rotationDeg[1]),
      THREE.MathUtils.degToRad(rotationDeg[2]),
    );
    item.group.scale.setScalar(scale);
    item.group.visible = item.visible;
  }

  applyTint(item: AttachedObjItem): void {
    const color = new THREE.Color(item.tintColor);
    item.group.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const mat of mats) {
        if (mat instanceof THREE.MeshStandardMaterial) {
          if (!mat.userData.originalColor) {
            mat.userData.originalColor = mat.color.clone();
          }
          mat.color.copy(item.useTint ? color : (mat.userData.originalColor as THREE.Color));
        }
      }
    });
  }

  resetTransform(item: AttachedObjItem): void {
    item.transform = cloneTransform(item.defaultTransform);
    this.applyTransform(item);
  }

  removeItem(id: string): void {
    const index = this.items.findIndex((x) => x.id === id);
    if (index < 0) return;
    const [removed] = this.items.splice(index, 1);
    this.root.remove(removed.group);
    removed.group.traverse((child) => {
      if (child instanceof THREE.Mesh) {
        child.geometry.dispose();
        const mats = Array.isArray(child.material) ? child.material : [child.material];
        for (const m of mats) m.dispose();
      }
    });
  }

  clearAll(): void {
    for (const item of [...this.items]) this.removeItem(item.id);
  }
}
