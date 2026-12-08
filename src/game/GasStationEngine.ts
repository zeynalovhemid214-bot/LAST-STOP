import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Sky } from 'three/addons/objects/Sky.js';
import { SoundEngine } from './audio';
import { AABB, buildStaticColliders, resolveCircleCollisions } from './collision';
import {
  PRODUCTS,
  SAVE_STORAGE_KEY,
  STORE_LAYOUT,
  WORLD_BOUNDS,
} from './constants';
import {
  calculateEffectiveCarWashPrice,
  calculateFuelSaleTotal,
  completeCarWashSale,
  completeCheckoutSale,
  completeFuelSale,
  createInitialGameState,
  deserializeSaveData,
  findNextRestockTask,
  formatTimeOfDay,
  getCurrentObjectiveAz,
  getTotalShelfStock,
  payDailyOperatingCosts,
  restockShelfWithProduct,
  serializeSaveData,
  takeRandomAvailableShelfItem,
} from './economy';
import {
  createCompositeCustomer,
  createCompositeVehicle,
  createCompositeWorker,
  CustomerActor,
  pickRandomCarColor,
  pickRandomVehicleStyle,
  VehicleActor,
  WorkerActor,
} from './entities';
import { createProceduralTextures, ProceduralTextureSet } from './textures';
import { buildGasStationWorld, BuiltWorld, InteractableMeta } from './worldBuilder';
import {
  ActiveCarWashHud,
  ActivePumpHud,
  CheckoutItem,
  GamePhase,
  GameSettings,
  HudSnapshot,
  PersistentGameState,
  ProductId,
  StaffRole,
} from '../types/game';

interface PumpSimulation {
  pumpId: string;
  car: VehicleActor | null;
  status: 'idle' | 'waiting_car' | 'ready' | 'fueling' | 'awaiting_payment';
  liters: number;
  targetLiters: number;
}

interface CarWashSimulation {
  bayId: string;
  car: VehicleActor | null;
  status: 'idle' | 'waiting_car' | 'ready' | 'washing' | 'awaiting_payment';
  progress: number;
  foamTimer: number;
}

interface PooledParticle {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  life: number;
  maxLife: number;
  color: number;
}

const _vec3 = new THREE.Vector3();
const _forward = new THREE.Vector3();
const _right = new THREE.Vector3();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _mat4 = new THREE.Matrix4();
const _pColor = new THREE.Color();

export class GasStationEngine {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private sky: Sky;
  private sunDir = new THREE.Vector3();
  private sunLight: THREE.DirectionalLight;
  private hemiLight: THREE.HemisphereLight;
  private textures: ProceduralTextureSet;
  private world: BuiltWorld;
  private sound = new SoundEngine();

  private isSoftwareGl: boolean;
  private frameId = 0;
  private lastTime = performance.now();
  private disposed = false;

  // Game State
  private phase: GamePhase = 'title';
  private state: PersistentGameState;
  private settings: GameSettings;
  private colliders: AABB[] = [];
  private onHudUpdate: (hud: HudSnapshot) => void;
  private onPhaseRequest: (phase: GamePhase) => void;

  // Player Physics & Camera
  private playerPos = new THREE.Vector3(-2.6, 1.68, 2.2);
  private playerYaw = -0.38;
  private playerPitch = -0.02;
  private modalOpen = false;
  private keysHeld = new Set<string>();
  private justPressed = new Set<string>();
  private walkBobPhase = 0;
  private footstepTimer = 0;
  private pointerLocked = false;
  private isDraggingLook = false;
  private mobileMoveX = 0;
  private mobileMoveY = 0;

  // Carry & Interaction
  private carriedProductId: ProductId | null = null;
  private carriedUnits = 0;
  private raycaster = new THREE.Raycaster();
  private centerNDC = new THREE.Vector2(0, 0);
  private currentTarget: InteractableMeta | null = null;
  private currentTargetDist = 999;

  // Checkout & Pumps Simulation
  private checkoutQueue: CustomerActor[] = [];
  private scannedForCurrentCustomer = 0;
  private pumpsSim: Record<string, PumpSimulation> = {
    pump_1: { pumpId: 'pump_1', car: null, status: 'idle', liters: 0, targetLiters: 0 },
    pump_2: { pumpId: 'pump_2', car: null, status: 'idle', liters: 0, targetLiters: 0 },
  };
  private washSim: Record<string, CarWashSimulation> = {
    wash_1: { bayId: 'wash_1', car: null, status: 'idle', progress: 0, foamTimer: 0 },
    wash_2: { bayId: 'wash_2', car: null, status: 'idle', progress: 0, foamTimer: 0 },
  };

  // Actors & Traffic
  private customers: CustomerActor[] = [];
  private workers: Partial<Record<StaffRole, WorkerActor>> = {};
  private vehicles: VehicleActor[] = [];
  private trafficSpawnTimer = 1.5;
  private customerSpawnTimer = 3.0;
  private fuelCarSpawnTimer = 5.0;
  private carWashSpawnTimer = 7.5;
  private actorSeq = 1;
  private doorOpenAmount = 0;
  private doorWasOpen = false;

  // Pooled Particles (zero-GC)
  private particleCount = 48;
  private particleMesh: THREE.InstancedMesh;
  private particles: PooledParticle[] = [];
  private particleCursor = 0;

  // Notification & Throttling
  private notificationAz: string | null = null;
  private notificationTimer = 0;
  private hudEmitTimer = 0;
  private autosaveTimer = 0;
  private titlePanAngle = 0;

  constructor(
    container: HTMLElement,
    initialState: PersistentGameState,
    initialSettings: GameSettings,
    onHudUpdate: (hud: HudSnapshot) => void,
    onPhaseRequest: (phase: GamePhase) => void,
  ) {
    this.container = container;
    this.state = initialState;
    this.settings = initialSettings;
    this.onHudUpdate = onHudUpdate;
    this.onPhaseRequest = onPhaseRequest;

    this.isSoftwareGl = (() => {
      const probe = document.createElement('canvas').getContext('webgl2');
      if (!probe) return true;
      const ext = probe.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : probe.RENDERER;
      const gpu = String(probe.getParameter(param));
      probe.getExtension('WEBGL_lose_context')?.loseContext();
      return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    })();

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl && initialSettings.graphicsQuality !== 'low',
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.shadowMap.enabled =
      !this.isSoftwareGl && initialSettings.graphicsQuality !== 'low';
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.applyQualityPixelRatio();

    const width = Math.max(320, container.clientWidth || window.innerWidth);
    const height = Math.max(240, container.clientHeight || window.innerHeight);
    this.renderer.setSize(width, height);
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0xcbd5e1, 0.0062);

    this.camera = new THREE.PerspectiveCamera(68, width / height, 0.1, 220);
    this.camera.rotation.order = 'YXZ';

    // Mandatory RoomEnvironment PMREM for metallic/glass PBR clarity
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    // Sky
    this.sky = new Sky();
    this.sky.scale.setScalar(400);
    this.scene.add(this.sky);
    const skyUniforms = this.sky.material.uniforms;
    skyUniforms['turbidity'].value = 3.2;
    skyUniforms['rayleigh'].value = 1.1;
    skyUniforms['mieCoefficient'].value = 0.004;
    skyUniforms['mieDirectionalG'].value = 0.78;

    // Warm/Cool Lighting Rig (1 shadow caster)
    this.hemiLight = new THREE.HemisphereLight(0x93c5fd, 0x9a7b56, 0.75);
    this.scene.add(this.hemiLight);

    this.sunLight = new THREE.DirectionalLight(0xfff1d6, 1.65);
    this.sunLight.position.set(22, 26, 16);
    this.sunLight.castShadow = !this.isSoftwareGl;
    this.sunLight.shadow.mapSize.set(1024, 1024);
    this.sunLight.shadow.camera.near = 2;
    this.sunLight.shadow.camera.far = 70;
    const d = 24;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.02;
    this.scene.add(this.sunLight);

    // Textures & World
    this.textures = createProceduralTextures(this.renderer.capabilities.getMaxAnisotropy());
    this.world = buildGasStationWorld(this.textures, this.isSoftwareGl);
    this.scene.add(this.world.root);

    // Pooled Particles
    const pGeo = new THREE.SphereGeometry(0.06, 6, 6);
    const pMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.particleMesh = new THREE.InstancedMesh(pGeo, pMat, this.particleCount);
    this.particleMesh.frustumCulled = false;
    for (let i = 0; i < this.particleCount; i++) {
      this.particles.push({
        active: false,
        x: 0,
        y: -10,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        life: 0,
        maxLife: 1,
        color: 0x4ade80,
      });
      _mat4.makeScale(0, 0, 0);
      this.particleMesh.setMatrixAt(i, _mat4);
      this.particleMesh.setColorAt(i, _pColor.setHex(0x4ade80));
    }
    this.scene.add(this.particleMesh);

    // Sync world state & colliders
    this.syncWorldFromState();
    this.updateLightingForTime();

    // Seed initial highway traffic so Title Screen looks alive immediately
    this.spawnHighwayVehicle(-22, 1);
    this.spawnHighwayVehicle(18, -1);

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    this.sound.setVolume(this.settings.masterVolume, this.settings.muted);
    this.bindEvents();
    this.emitHud();
    this.scheduleNextTick();
  }

  private applyQualityPixelRatio(): void {
    if (this.isSoftwareGl) {
      this.renderer.setPixelRatio(1);
      return;
    }
    const q = this.settings.graphicsQuality;
    const cap = q === 'low' ? 1.0 : q === 'medium' ? 1.5 : 2.0;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, cap));
  }

  private bindEvents(): void {
    window.addEventListener('resize', this.handleResize);
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleWindowBlur);
    document.addEventListener('visibilitychange', this.handleVisibilityChange);
    document.addEventListener('pointerlockchange', this.handlePointerLockChange);
    document.addEventListener('mousemove', this.handleMouseMove);

    const canvas = this.renderer.domElement;
    canvas.addEventListener('mousedown', this.handleCanvasMouseDown);
    window.addEventListener('mouseup', this.handleMouseUp);
  }

  private unbindEvents(): void {
    window.removeEventListener('resize', this.handleResize);
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleWindowBlur);
    document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    document.removeEventListener('pointerlockchange', this.handlePointerLockChange);
    document.removeEventListener('mousemove', this.handleMouseMove);
    const canvas = this.renderer.domElement;
    canvas.removeEventListener('mousedown', this.handleCanvasMouseDown);
    window.removeEventListener('mouseup', this.handleMouseUp);
  }

  private handleResize = (): void => {
    if (this.disposed) return;
    const w = Math.max(320, this.container.clientWidth || window.innerWidth);
    const h = Math.max(240, this.container.clientHeight || window.innerHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  private handleKeyDown = (e: KeyboardEvent): void => {
    if (this.phase !== 'playing' || this.modalOpen) return;
    if (e.code === 'Escape' || e.code === 'KeyP') {
      e.preventDefault();
      this.exitPointerLock();
      this.onPhaseRequest('paused');
      return;
    }
    if (!this.keysHeld.has(e.code)) {
      this.justPressed.add(e.code);
    }
    this.keysHeld.add(e.code);
  };

  public setModalOpen(open: boolean): void {
    this.modalOpen = open;
    if (open) {
      this.keysHeld.clear();
      this.justPressed.clear();
      this.isDraggingLook = false;
    }
  }

  private handleKeyUp = (e: KeyboardEvent): void => {
    this.keysHeld.delete(e.code);
  };

  private handleWindowBlur = (): void => {
    this.keysHeld.clear();
    this.justPressed.clear();
    this.isDraggingLook = false;
    this.mobileMoveX = 0;
    this.mobileMoveY = 0;
  };

  private handleVisibilityChange = (): void => {
    if (document.hidden) {
      this.handleWindowBlur();
    }
  };

  private handlePointerLockChange = (): void => {
    this.pointerLocked = document.pointerLockElement === this.renderer.domElement;
    this.emitHud();
  };

  private handleCanvasMouseDown = (): void => {
    if (this.phase !== 'playing') return;
    this.sound.unlock();
    if (!this.settings.mobileControls && !this.pointerLocked) {
      try {
        this.renderer.domElement.requestPointerLock?.();
      } catch {
        // Fallback to drag look in headless/sandbox environments
      }
    }
    this.isDraggingLook = true;
  };

  private handleMouseUp = (): void => {
    this.isDraggingLook = false;
  };

  private handleMouseMove = (e: MouseEvent): void => {
    if (this.phase !== 'playing') return;
    if (!this.pointerLocked && !this.isDraggingLook) return;
    const sens = 0.0022 * this.settings.mouseSensitivity;
    this.playerYaw -= e.movementX * sens;
    this.playerPitch = THREE.MathUtils.clamp(
      this.playerPitch - e.movementY * sens,
      -1.25,
      1.25,
    );
  };

  public applyLookDelta(dx: number, dy: number): void {
    if (this.phase !== 'playing') return;
    const sens = 0.0032 * this.settings.mouseSensitivity;
    this.playerYaw -= dx * sens;
    this.playerPitch = THREE.MathUtils.clamp(this.playerPitch - dy * sens, -1.25, 1.25);
  }

  public setMobileMove(x: number, y: number): void {
    this.mobileMoveX = THREE.MathUtils.clamp(x, -1, 1);
    this.mobileMoveY = THREE.MathUtils.clamp(y, -1, 1);
  }

  public triggerInteractAction(): void {
    if (this.phase !== 'playing') return;
    this.sound.unlock();
    this.justPressed.add('KeyE');
  }

  public setPhase(next: GamePhase): void {
    this.phase = next;
    if (next !== 'playing') {
      this.keysHeld.clear();
      this.justPressed.clear();
      this.isDraggingLook = false;
      this.sound.setFuelPumpSound(false);
      this.exitPointerLock();
    } else {
      this.sound.unlock();
      // Reset camera orientation cleanly when entering from title
      this.camera.position.copy(this.playerPos);
      _euler.set(this.playerPitch, this.playerYaw, 0, 'YXZ');
      this.camera.quaternion.setFromEuler(_euler);
    }
    this.emitHud();
  }

  public requestPointerLock(): void {
    if (this.phase !== 'playing' || this.settings.mobileControls) return;
    try {
      this.renderer.domElement.requestPointerLock?.();
    } catch {
      // ignore if unsupported
    }
  }

  public exitPointerLock(): void {
    if (document.pointerLockElement) {
      document.exitPointerLock?.();
    }
    this.pointerLocked = false;
  }

  public getState(): PersistentGameState {
    return this.state;
  }

  public replaceState(nextState: PersistentGameState): void {
    this.state = nextState;
    this.carriedProductId = null;
    this.carriedUnits = 0;
    this.scannedForCurrentCustomer = 0;

    // Clear active actors cleanly
    for (const c of this.customers) this.scene.remove(c.group);
    this.customers = [];
    this.checkoutQueue = [];
    for (const w of Object.values(this.workers)) {
      if (w) this.scene.remove(w.group);
    }
    this.workers = {};
    for (const v of this.vehicles) {
      if (v.isCustomerCar) this.scene.remove(v.group);
    }
    this.vehicles = this.vehicles.filter((v) => !v.isCustomerCar);
    this.pumpsSim.pump_1 = { pumpId: 'pump_1', car: null, status: 'idle', liters: 0, targetLiters: 0 };
    this.pumpsSim.pump_2 = { pumpId: 'pump_2', car: null, status: 'idle', liters: 0, targetLiters: 0 };
    this.washSim.wash_1 = { bayId: 'wash_1', car: null, status: 'idle', progress: 0, foamTimer: 0 };
    this.washSim.wash_2 = { bayId: 'wash_2', car: null, status: 'idle', progress: 0, foamTimer: 0 };

    this.playerPos.set(-2.6, 1.68, 2.2);
    this.playerYaw = -0.38;
    this.playerPitch = -0.02;

    this.syncWorldFromState();
    this.saveToLocalStorage();
    this.emitHud();
  }

  public updateSettings(next: GameSettings): void {
    this.settings = next;
    this.sound.setVolume(next.masterVolume, next.muted);
    this.applyQualityPixelRatio();
    this.renderer.shadowMap.enabled = !this.isSoftwareGl && next.graphicsQuality !== 'low';
    this.emitHud();
  }

  public syncWorldFromState(): void {
    this.colliders = buildStaticColliders(this.state.upgrades);
    this.world.updateShelfMeshes(this.state);
    this.world.updateStorageCrates(this.state);
    this.world.updateUpgradesVisibility(this.state);
    this.world.updateTotemPrice(this.state.fuelRetailPrice);
    this.syncWorkersFromState();
    for (const pid of ['pump_1', 'pump_2']) {
      const sim = this.pumpsSim[pid];
      this.world.updatePumpDisplay(
        pid,
        sim.liters,
        calculateFuelSaleTotal(sim.liters, this.state.fuelRetailPrice),
        this.state.fuelRetailPrice,
        sim.status === 'fueling'
          ? 'DOLDURULUR'
          : sim.status === 'awaiting_payment'
            ? 'ÖDƏNİŞ'
            : sim.status === 'ready'
              ? 'HAZIR'
              : 'BOŞ',
      );
    }
    const washPrice = calculateEffectiveCarWashPrice(this.state);
    for (const wid of ['wash_1', 'wash_2']) {
      const wsim = this.washSim[wid];
      this.world.updateCarWashDisplay(
        wid,
        wsim.progress,
        washPrice,
        wsim.status === 'washing'
          ? 'YUYULUR'
          : wsim.status === 'awaiting_payment'
            ? 'ÖDƏNİŞ'
            : wsim.status === 'ready'
              ? 'HAZIR'
              : 'BOŞ',
      );
    }
    this.emitHud();
  }

  public notify(msg: string, playUpgradeAudio = false): void {
    this.notificationAz = msg;
    this.notificationTimer = 3.2;
    if (playUpgradeAudio) this.sound.playUpgradeFanfare();
    this.emitHud();
  }

  public saveToLocalStorage(): void {
    try {
      localStorage.setItem(SAVE_STORAGE_KEY, serializeSaveData(this.state));
    } catch {
      // ignore storage quota errors
    }
  }

  public static loadSavedState(): PersistentGameState | null {
    try {
      return deserializeSaveData(localStorage.getItem(SAVE_STORAGE_KEY));
    } catch {
      return null;
    }
  }

  public static clearSavedState(): void {
    try {
      localStorage.removeItem(SAVE_STORAGE_KEY);
    } catch {
      // ignore
    }
  }

  public static createFreshState(): PersistentGameState {
    return createInitialGameState();
  }

  private scheduleNextTick(): void {
    if (this.disposed) return;
    if (this.isSoftwareGl) {
      this.afterDraw(this.tick);
    } else {
      this.frameId = requestAnimationFrame(this.tick);
    }
  }

  private afterDraw(cb: () => void): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) return;
      const status = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
      if (status === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 5);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 80);
      }
    };
    this.frameId = window.setTimeout(poll, 5);
  }

  private tick = (): void => {
    if (this.disposed) return;
    const now = performance.now();
    const rawDt = (now - this.lastTime) / 1000;
    this.lastTime = now;
    const dt = Math.min(Math.max(rawDt, 0.001), 0.05);

    if (this.phase === 'title') {
      this.updateTitlePan(dt);
      this.updateVehicles(dt);
      this.updateLightingForTime();
    } else if (this.phase === 'playing') {
      this.updatePlayer(dt);
      this.updateRaycastPrompt();
      this.handleInteractionKey();
      this.updateTimeAndLighting(dt);
      this.updateDoorAnimation(dt);
      this.updateCustomers(dt);
      this.updateWorkers(dt);
      this.updateVehicles(dt);
      this.updatePumps(dt);
      this.updateCarWashes(dt);
      this.updateParticles(dt);

      if (this.notificationTimer > 0) {
        this.notificationTimer -= dt;
        if (this.notificationTimer <= 0) {
          this.notificationAz = null;
        }
      }

      this.autosaveTimer += dt;
      if (this.autosaveTimer >= 6.0) {
        this.autosaveTimer = 0;
        this.saveToLocalStorage();
      }

      this.hudEmitTimer += dt;
      if (this.hudEmitTimer >= 0.1) {
        this.hudEmitTimer = 0;
        this.emitHud();
      }
    }

    this.justPressed.clear();
    this.renderer.render(this.scene, this.camera);
    this.scheduleNextTick();
  };

  private updateTitlePan(dt: number): void {
    this.titlePanAngle += dt * 0.12;
    const cx = 10.5 + Math.sin(this.titlePanAngle) * 5.5;
    const cz = 15.5 + Math.cos(this.titlePanAngle) * 3.5;
    this.camera.position.set(cx, 5.4, cz);
    this.camera.lookAt(-1.2, 2.1, -1.5);
  }

  private updatePlayer(dt: number): void {
    let moveForward = 0;
    let moveRight = 0;
    if (this.keysHeld.has('KeyW') || this.keysHeld.has('ArrowUp')) moveForward += 1;
    if (this.keysHeld.has('KeyS') || this.keysHeld.has('ArrowDown')) moveForward -= 1;
    if (this.keysHeld.has('KeyD') || this.keysHeld.has('ArrowRight')) moveRight += 1;
    if (this.keysHeld.has('KeyA') || this.keysHeld.has('ArrowLeft')) moveRight -= 1;

    moveForward += this.mobileMoveY;
    moveRight += this.mobileMoveX;

    const isMoving = Math.abs(moveForward) > 0.05 || Math.abs(moveRight) > 0.05;
    const sprinting =
      (this.keysHeld.has('ShiftLeft') || this.keysHeld.has('ShiftRight')) && moveForward > 0;
    const speed = sprinting ? 6.4 : 4.1;

    if (isMoving) {
      _forward.set(-Math.sin(this.playerYaw), 0, -Math.cos(this.playerYaw)).normalize();
      _right.set(Math.cos(this.playerYaw), 0, -Math.sin(this.playerYaw)).normalize();

      _vec3.set(0, 0, 0);
      _vec3.addScaledVector(_forward, moveForward);
      _vec3.addScaledVector(_right, moveRight);
      if (_vec3.lengthSq() > 1) _vec3.normalize();

      const nextX = this.playerPos.x + _vec3.x * speed * dt;
      const nextZ = this.playerPos.z + _vec3.z * speed * dt;
      const resolved = resolveCircleCollisions(nextX, nextZ, 0.42, this.colliders, WORLD_BOUNDS);
      this.playerPos.x = resolved.x;
      this.playerPos.z = resolved.z;

      this.walkBobPhase += dt * (sprinting ? 12 : 8.5);
      this.footstepTimer -= dt;
      if (this.footstepTimer <= 0) {
        this.sound.playFootstep(sprinting);
        this.footstepTimer = sprinting ? 0.34 : 0.48;
      }
    } else {
      this.walkBobPhase = THREE.MathUtils.damp(this.walkBobPhase, 0, 8, dt);
    }

    const bobOffset = isMoving ? Math.sin(this.walkBobPhase) * 0.035 : 0;
    this.camera.position.set(this.playerPos.x, 1.68 + bobOffset, this.playerPos.z);
    _euler.set(this.playerPitch, this.playerYaw, 0, 'YXZ');
    this.camera.quaternion.setFromEuler(_euler);
  }

  private updateRaycastPrompt(): void {
    this.raycaster.setFromCamera(this.centerNDC, this.camera);
    this.raycaster.far = 3.4;
    const hits = this.raycaster.intersectObjects(this.world.interactables, false);
    if (hits.length > 0 && hits[0].object.visible) {
      const meta = hits[0].object.userData.interact as InteractableMeta | undefined;
      if (meta) {
        this.currentTarget = meta;
        this.currentTargetDist = hits[0].distance;
        return;
      }
    }
    this.currentTarget = null;
    this.currentTargetDist = 999;
  }

  private handleInteractionKey(): void {
    if (!this.justPressed.has('KeyE')) return;
    if (!this.currentTarget || this.currentTargetDist > 3.4) return;

    const target = this.currentTarget;

    if (target.type === 'storage_crate' && target.productId) {
      const pid = target.productId;
      const available = this.state.storageStock[pid] || 0;
      if (available <= 0) {
        this.notify(`${PRODUCTS[pid].nameAz} anbarda bitib! Tab ilə sifariş verin.`);
        return;
      }
      if (this.carriedProductId && this.carriedUnits > 0) {
        // Put back carried items if clicking same or warn
        if (this.carriedProductId === pid) {
          this.state.storageStock[pid] += this.carriedUnits;
          this.carriedProductId = null;
          this.carriedUnits = 0;
          this.world.updateStorageCrates(this.state);
          this.sound.playPickup();
          this.notify('Qutu anbara qaytarıldı.');
          this.emitHud();
          return;
        }
        this.notify('Əlinizdə artıq başqa qutu var!');
        return;
      }
      const take = Math.min(PRODUCTS[pid].boxSize, available);
      this.state.storageStock[pid] -= take;
      this.carriedProductId = pid;
      this.carriedUnits = take;
      this.world.updateStorageCrates(this.state);
      this.sound.playPickup();
      this.notify(`${PRODUCTS[pid].nameAz} qutusu götürüldü (${take} ədəd). Rəfə aparın.`);
      this.emitHud();
      return;
    }

    if (target.type === 'shelf') {
      if (!this.carriedProductId || this.carriedUnits <= 0) {
        this.notify('Rəfi doldurmaq üçün əvvəl anbardan qutu götürün.');
        return;
      }
      const res = restockShelfWithProduct(
        this.state,
        target.id,
        this.carriedProductId,
        this.carriedUnits,
      );
      if (res.added > 0) {
        const pname = PRODUCTS[this.carriedProductId].nameAz;
        this.carriedUnits = res.remainingCarryUnits;
        if (this.carriedUnits <= 0) {
          this.carriedProductId = null;
          this.carriedUnits = 0;
        }
        this.world.updateShelfMeshes(this.state);
        this.sound.playRestock();
        this.notify(`${pname} rəfə düzüldü (+${res.added} ədəd).`);
        this.saveToLocalStorage();
      } else {
        this.notify('Bu rəfdə uyğun boş yer yoxdur.');
      }
      this.emitHud();
      return;
    }

    if (target.type === 'checkout') {
      const frontCustomer = this.checkoutQueue[0];
      if (!frontCustomer) {
        this.notify('Kassada gözləyən müştəri yoxdur.');
        return;
      }
      const totalItems = frontCustomer.cart.reduce((s, i) => s + i.quantity, 0);
      if (this.scannedForCurrentCustomer < totalItems) {
        this.scannedForCurrentCustomer += 1;
        this.sound.playScannerBeep();
        if (this.scannedForCurrentCustomer >= totalItems) {
          // Complete sale immediately on final scan or next E? Let's make final scan + payment feel snappy:
          // If 1 item, scan & pay in 2 steps or let player press E once more to accept cash!
          this.notify('Bütün məhsullar skan olundu! Ödənişi almaq üçün [E] basın.');
        }
      } else {
        const waitPenalty = frontCustomer.waitTimer > 24 ? 3 : 0;
        const { earned } = completeCheckoutSale(this.state, frontCustomer.cart, waitPenalty);
        this.sound.playCashRegister();
        this.spawnParticleBurst(-4.1, 1.35, -5.0, 12, 0x4ade80);
        this.notify(`Satış tamamlandı! +$${earned.toFixed(2)}`);
        this.sendCustomerToExit(frontCustomer);
        this.checkoutQueue.shift();
        this.scannedForCurrentCustomer = 0;
        this.saveToLocalStorage();
      }
      this.emitHud();
      return;
    }

    if (target.type === 'pump') {
      const sim = this.pumpsSim[target.id];
      if (!sim) return;
      if (sim.status === 'ready') {
        sim.status = 'fueling';
        this.sound.setFuelPumpSound(true);
        this.notify('Yanacaq doldurulur...');
      } else if (sim.status === 'awaiting_payment') {
        const { revenue, profit } = completeFuelSale(this.state, sim.liters);
        this.sound.playCashRegister();
        const pumpPos = this.world.pumps[sim.pumpId].group.position;
        this.spawnParticleBurst(pumpPos.x, 1.6, pumpPos.z, 12, 0xfbbf24);
        this.notify(`Yanacaq ödənildi! Satış: $${revenue.toFixed(2)} (Xalis +$${profit.toFixed(2)})`);
        if (sim.car) {
          this.releaseCarFromPump(sim.car);
        }
        sim.car = null;
        sim.status = 'idle';
        sim.liters = 0;
        sim.targetLiters = 0;
        this.saveToLocalStorage();
      } else if (sim.status === 'idle') {
        this.notify('Bu nasosda avtomobil gözləmir.');
      }
      this.emitHud();
      return;
    }

    if (target.type === 'car_wash') {
      const wsim = this.washSim[target.id];
      if (!wsim) return;
      if (wsim.status === 'ready') {
        wsim.status = 'washing';
        this.sound.playDoorChime();
        this.notify('Avtomobil yuyulur...');
      } else if (wsim.status === 'awaiting_payment') {
        const { revenue, profit } = completeCarWashSale(this.state);
        this.sound.playCashRegister();
        const bayPos = this.world.carWashes[wsim.bayId].group.position;
        this.spawnParticleBurst(bayPos.x, 1.8, bayPos.z, 12, 0x38bdf8);
        this.notify(`Avtoyuma ödənildi! Satış: $${revenue.toFixed(2)} (Xalis +$${profit.toFixed(2)})`);
        if (wsim.car) {
          this.releaseCarFromWash(wsim.car);
        }
        wsim.car = null;
        wsim.status = 'idle';
        wsim.progress = 0;
        wsim.foamTimer = 0;
        this.saveToLocalStorage();
      } else if (wsim.status === 'idle') {
        this.notify('Bu avtoyuma boksunda avtomobil gözləmir.');
      }
      this.emitHud();
    }
  }

  private updateTimeAndLighting(dt: number): void {
    // 1 real second = 3 in-game minutes (12 min per real 4s -> full 24h cycle in ~8 min)
    this.state.timeOfDay += dt * 0.05;
    if (this.state.timeOfDay >= 24) {
      this.state.timeOfDay -= 24;
      this.state.dayCount += 1;
      const costs = payDailyOperatingCosts(this.state);
      this.notify(
        `Yeni gün! Gündəlik xərclər: -$${costs.total.toFixed(2)} (İcarə: $${costs.upkeep.toFixed(0)}, Maaş: $${costs.wages.toFixed(0)})`,
      );
    }
    this.updateLightingForTime();
  }

  public syncWorkersFromState(): void {
    const roles: StaffRole[] = [
      'pump_attendant',
      'pump_attendant_2',
      'car_washer',
      'cashier',
      'stocker',
    ];
    for (const role of roles) {
      const unlocked = role !== 'pump_attendant_2' || Boolean(this.state.upgrades.second_pump);
      const hired = unlocked && Boolean(this.state.staff[role]);
      const existing = this.workers[role];
      if (hired && !existing) {
        const actor = createCompositeWorker(role, this.textures.contactShadowMap);
        this.scene.add(actor.group);
        this.workers[role] = actor;
      } else if (!hired && existing) {
        // Return reserved stocker box items if fired mid-delivery
        if (role === 'stocker' && existing.stockerJob && existing.carriedBoxMesh.visible) {
          this.state.storageStock[existing.stockerJob.productId] += existing.stockerJob.units;
          this.world.updateStorageCrates(this.state);
        }
        this.scene.remove(existing.group);
        delete this.workers[role];
      }
    }
  }

  private animateWorkerWalk(w: WorkerActor, dt: number): boolean {
    if (w.waypoints.length === 0) {
      w.leftLeg.rotation.x = THREE.MathUtils.damp(w.leftLeg.rotation.x, 0, 8, dt);
      w.rightLeg.rotation.x = THREE.MathUtils.damp(w.rightLeg.rotation.x, 0, 8, dt);
      w.leftArm.rotation.x = THREE.MathUtils.damp(w.leftArm.rotation.x, 0, 8, dt);
      w.rightArm.rotation.x = THREE.MathUtils.damp(w.rightArm.rotation.x, 0, 8, dt);
      return false;
    }

    const wp = w.waypoints[0];
    const dx = wp.x - w.group.position.x;
    const dz = wp.z - w.group.position.z;
    const dist = Math.hypot(dx, dz);
    if (dist < 0.2) {
      w.waypoints.shift();
      return true;
    }

    const speed = 2.4;
    w.group.position.x += (dx / dist) * speed * dt;
    w.group.position.z += (dz / dist) * speed * dt;
    w.group.rotation.y = Math.atan2(dx, dz);

    w.walkPhase += dt * 8.5;
    const swing = Math.sin(w.walkPhase) * 0.52;
    w.leftLeg.rotation.x = swing;
    w.rightLeg.rotation.x = -swing;
    w.leftArm.rotation.x = -swing * 0.6;
    w.rightArm.rotation.x = swing * 0.6;
    return true;
  }

  private getShelfWaypoint(shelfId: string): { x: number; z: number } {
    if (shelfId === 'shelf_1') return { x: -1.8, z: -8.3 };
    if (shelfId === 'shelf_2') return { x: -1.8, z: -10.2 };
    if (shelfId === 'shelf_3') return { x: 0.65, z: -5.1 };
    return { x: -4.7, z: -10.6 };
  }

  private updatePumpAttendantWorker(
    worker: WorkerActor | undefined,
    pumpId: 'pump_1' | 'pump_2',
    standX: number,
    labelAz: string,
    dt: number,
  ): void {
    if (!worker) return;
    const moving = this.animateWorkerWalk(worker, dt);
    if (moving) return;

    worker.taskTimer -= dt;
    const sim = this.pumpsSim[pumpId];
    if (sim && (sim.status === 'ready' || sim.status === 'awaiting_payment')) {
      const distToPump = Math.hypot(worker.group.position.x - standX, worker.group.position.z - 4.4);
      if (distToPump > 0.6) {
        worker.waypoints = [{ x: standX, z: 4.4 }];
        return;
      }
      worker.group.rotation.y = 0; // face pump/car (+Z)
      if (worker.taskTimer <= 0) {
        if (sim.status === 'ready') {
          sim.status = 'fueling';
          this.sound.setFuelPumpSound(true);
          worker.taskTimer = 0.7;
        } else if (sim.status === 'awaiting_payment') {
          const { revenue } = completeFuelSale(this.state, sim.liters);
          this.sound.playCashRegister();
          const pumpPos = this.world.pumps[sim.pumpId].group.position;
          this.spawnParticleBurst(pumpPos.x, 1.6, pumpPos.z, 10, 0xfbbf24);
          this.notify(`${labelAz} ödənişi qəbul etdi (+$${revenue.toFixed(2)})`);
          if (sim.car) this.releaseCarFromPump(sim.car);
          sim.car = null;
          sim.status = 'idle';
          sim.liters = 0;
          sim.targetLiters = 0;
          worker.taskTimer = 0.8;
        }
      }
    } else {
      worker.taskTimer = Math.max(0, worker.taskTimer);
    }
  }

  private updateWorkers(dt: number): void {
    // 1. Pump Attendants (1-ci və 2-ci Nasos Pompaçıları)
    this.updatePumpAttendantWorker(
      this.workers.pump_attendant,
      'pump_1',
      -1.6,
      '1-ci Pompaçı',
      dt,
    );
    if (this.state.upgrades.second_pump) {
      this.updatePumpAttendantWorker(
        this.workers.pump_attendant_2,
        'pump_2',
        7.2,
        '2-ci Pompaçı',
        dt,
      );
    }

    // 1b. Car Washer (Avtoyuma İşçisi)
    const carWasher = this.workers.car_washer;
    if (carWasher) {
      const moving = this.animateWorkerWalk(carWasher, dt);
      if (!moving) {
        carWasher.taskTimer -= dt;
        const bayIds = this.state.upgrades.car_wash_expand ? ['wash_1', 'wash_2'] : ['wash_1'];
        for (const bid of bayIds) {
          const wsim = this.washSim[bid];
          if (!wsim) continue;
          if (wsim.status === 'ready' || wsim.status === 'awaiting_payment') {
            const standX = bid === 'wash_1' ? 11.4 : 16.9;
            const distToBay = Math.hypot(
              carWasher.group.position.x - standX,
              carWasher.group.position.z - -4.8,
            );
            if (distToBay > 0.6) {
              carWasher.waypoints = [{ x: standX, z: -4.8 }];
              break;
            }
            carWasher.group.rotation.y = Math.PI / 2; // face car wash bay (+X)
            if (carWasher.taskTimer <= 0) {
              if (wsim.status === 'ready') {
                wsim.status = 'washing';
                carWasher.taskTimer = 0.7;
              } else if (wsim.status === 'awaiting_payment') {
                const { revenue } = completeCarWashSale(this.state);
                this.sound.playCashRegister();
                const bayPos = this.world.carWashes[wsim.bayId].group.position;
                this.spawnParticleBurst(bayPos.x, 1.8, bayPos.z, 10, 0x38bdf8);
                this.notify(`Avtoyuma işçisi ödənişi qəbul etdi (+$${revenue.toFixed(2)})`);
                if (wsim.car) this.releaseCarFromWash(wsim.car);
                wsim.car = null;
                wsim.status = 'idle';
                wsim.progress = 0;
                wsim.foamTimer = 0;
                carWasher.taskTimer = 0.8;
              }
            }
            break;
          }
        }
        carWasher.taskTimer = Math.max(0, carWasher.taskTimer);
      }
    }

    // 2. Cashier (Marketçi / Kassir)
    const cashier = this.workers.cashier;
    if (cashier) {
      const moving = this.animateWorkerWalk(cashier, dt);
      if (!moving) {
        cashier.group.rotation.y = 0; // face customer queue (+Z)
        const frontCustomer = this.checkoutQueue[0];
        if (frontCustomer && frontCustomer.waypoints.length === 0) {
          cashier.taskTimer -= dt;
          if (cashier.taskTimer <= 0) {
            const totalItems = frontCustomer.cart.reduce((s, i) => s + i.quantity, 0);
            if (this.scannedForCurrentCustomer < totalItems) {
              this.scannedForCurrentCustomer += 1;
              this.sound.playScannerBeep();
              cashier.taskTimer = 0.75;
            } else {
              const { earned } = completeCheckoutSale(this.state, frontCustomer.cart, 0);
              this.sound.playCashRegister();
              this.spawnParticleBurst(-4.1, 1.35, -5.0, 10, 0x4ade80);
              this.notify(`Kassir satışı tamamladı (+$${earned.toFixed(2)})`);
              this.sendCustomerToExit(frontCustomer);
              this.checkoutQueue.shift();
              this.scannedForCurrentCustomer = 0;
              cashier.taskTimer = 0.9;
            }
          }
        } else {
          cashier.taskTimer = 0.6;
        }
      }
    }

    // 3. Stocker (Rəf Dolduran)
    const stocker = this.workers.stocker;
    if (stocker) {
      const moving = this.animateWorkerWalk(stocker, dt);
      if (!moving) {
        if (stocker.stockerPhase === 'idle') {
          stocker.taskTimer -= dt;
          if (stocker.taskTimer <= 0) {
            const job = findNextRestockTask(this.state);
            if (job) {
              stocker.stockerJob = job;
              stocker.stockerPhase = 'to_storage';
              stocker.waypoints = [
                { x: 2.8, z: -8.7 },
                { x: 4.5, z: -8.7 },
              ];
            } else {
              stocker.taskTimer = 1.5;
            }
          }
        } else if (stocker.stockerPhase === 'to_storage') {
          const job = stocker.stockerJob;
          if (job && (this.state.storageStock[job.productId] || 0) > 0) {
            const take = Math.min(job.units, this.state.storageStock[job.productId]);
            this.state.storageStock[job.productId] -= take;
            job.units = take;
            this.world.updateStorageCrates(this.state);
            stocker.carriedBoxMesh.visible = true;
            stocker.stockerPhase = 'to_shelf';
            const shelfWp = this.getShelfWaypoint(job.shelfId);
            stocker.waypoints = [
              { x: 2.2, z: -8.7 },
              { x: 1.2, z: -8.7 },
              shelfWp,
            ];
          } else {
            stocker.stockerPhase = 'idle';
            stocker.stockerJob = null;
          }
        } else if (stocker.stockerPhase === 'to_shelf') {
          const job = stocker.stockerJob;
          if (job) {
            const res = restockShelfWithProduct(
              this.state,
              job.shelfId,
              job.productId,
              job.units,
            );
            if (res.remainingCarryUnits > 0) {
              this.state.storageStock[job.productId] += res.remainingCarryUnits;
              this.world.updateStorageCrates(this.state);
            }
            if (res.added > 0) {
              this.world.updateShelfMeshes(this.state);
              this.sound.playRestock();
            }
          }
          stocker.carriedBoxMesh.visible = false;
          stocker.stockerJob = null;
          stocker.stockerPhase = 'returning';
          stocker.waypoints = [
            { x: 1.2, z: -8.7 },
            { x: 3.4, z: -8.7 },
          ];
        } else if (stocker.stockerPhase === 'returning') {
          stocker.stockerPhase = 'idle';
          stocker.taskTimer = 1.0;
        }
      }
    }
  }

  private updateLightingForTime(): void {
    const t = this.state.timeOfDay;
    // Sun elevation peaks at 12:30, sets ~19:30, rises ~05:30
    const sunAngle = ((t - 6) / 24) * Math.PI * 2;
    const elevation = Math.sin(sunAngle);
    const phi = THREE.MathUtils.degToRad(90 - Math.max(-10, elevation * 68));
    const theta = THREE.MathUtils.degToRad(145);
    this.sunDir.setFromSphericalCoords(1, phi, theta);
    this.sky.material.uniforms['sunPosition'].value.copy(this.sunDir);

    this.sunLight.position.copy(this.sunDir).multiplyScalar(38);
    const dayFactor = THREE.MathUtils.smoothstep(elevation, -0.15, 0.35);

    this.sunLight.intensity = 0.15 + dayFactor * 1.65;
    this.hemiLight.intensity = 0.32 + dayFactor * 0.55;

    // Warm golden hour at dawn/dusk, crisp sky at noon, deep indigo at night
    const isGolden = elevation > -0.1 && elevation < 0.25;
    if (isGolden) {
      this.sunLight.color.setHex(0xffb86b);
      (this.scene.fog as THREE.FogExp2).color.setHex(0xd4a373);
    } else if (dayFactor > 0.3) {
      this.sunLight.color.setHex(0xfff4de);
      (this.scene.fog as THREE.FogExp2).color.setHex(0xbfd4e8);
    } else {
      this.sunLight.color.setHex(0x64748b);
      (this.scene.fog as THREE.FogExp2).color.setHex(0x0f172a);
    }

    // Night artificial lighting activation
    const nightBoost = 1.0 - dayFactor;
    const canopyIntensity = nightBoost > 0.25 ? nightBoost * 3.4 : 0;
    for (const light of this.world.nightLights.canopyLights) {
      light.intensity = canopyIntensity;
    }
    this.world.nightLights.streetLightLeft.intensity = nightBoost > 0.25 ? nightBoost * 3.0 : 0;
    this.world.nightLights.streetLightRight.intensity = nightBoost > 0.25 ? nightBoost * 3.0 : 0;
    this.world.nightLights.storeLight.intensity = 1.5 + nightBoost * 1.1;

    for (const mat of this.world.nightLights.emissiveFixtures) {
      mat.emissiveIntensity = 0.45 + nightBoost * 1.2;
    }
  }

  private updateDoorAnimation(dt: number): void {
    let someoneNearDoor =
      Math.abs(this.playerPos.x - STORE_LAYOUT.doorX) < 2.2 &&
      Math.abs(this.playerPos.z - STORE_LAYOUT.doorZ) < 2.4;

    if (!someoneNearDoor) {
      for (const c of this.customers) {
        if (
          Math.abs(c.group.position.x - STORE_LAYOUT.doorX) < 1.8 &&
          Math.abs(c.group.position.z - STORE_LAYOUT.doorZ) < 2.2
        ) {
          someoneNearDoor = true;
          break;
        }
      }
    }

    if (someoneNearDoor && !this.doorWasOpen) {
      this.doorWasOpen = true;
      if (this.phase === 'playing') this.sound.playDoorChime();
    } else if (!someoneNearDoor && this.doorOpenAmount < 0.08) {
      this.doorWasOpen = false;
    }

    const target = someoneNearDoor ? 1 : 0;
    this.doorOpenAmount = THREE.MathUtils.damp(this.doorOpenAmount, target, 7, dt);
    this.world.doorLeft.position.x = -0.6 - this.doorOpenAmount * 1.05;
    this.world.doorRight.position.x = 0.6 + this.doorOpenAmount * 1.05;
  }

  private updateCustomers(dt: number): void {
    const maxCustomers = this.state.upgrades.expand_shop ? 5 : 3;
    this.customerSpawnTimer -= dt;
    if (this.customerSpawnTimer <= 0 && this.customers.length < maxCustomers) {
      this.spawnCustomer();
      this.customerSpawnTimer = this.state.upgrades.expand_shop ? 7.5 : 10.5;
    }

    for (let i = this.customers.length - 1; i >= 0; i--) {
      const c = this.customers[i];
      if (c.waypoints.length > 0) {
        const wp = c.waypoints[0];
        const dx = wp.x - c.group.position.x;
        const dz = wp.z - c.group.position.z;
        const dist = Math.hypot(dx, dz);
        if (dist < 0.25) {
          c.waypoints.shift();
          if (c.waypoints.length === 0) {
            this.onCustomerArrivedAtDestination(c, i);
          }
        } else {
          const speed = 1.85;
          c.group.position.x += (dx / dist) * speed * dt;
          c.group.position.z += (dz / dist) * speed * dt;
          const targetRot = Math.atan2(dx, dz);
          c.group.rotation.y = targetRot;

          // Gait animation synced to motion
          c.walkPhase += dt * 7.5;
          const swing = Math.sin(c.walkPhase) * 0.55;
          c.leftLeg.rotation.x = swing;
          c.rightLeg.rotation.x = -swing;
          c.leftArm.rotation.x = -swing * 0.65;
          c.rightArm.rotation.x = swing * 0.65;
        }
      } else {
        // Idle at shelf or queue
        c.leftLeg.rotation.x = THREE.MathUtils.damp(c.leftLeg.rotation.x, 0, 8, dt);
        c.rightLeg.rotation.x = THREE.MathUtils.damp(c.rightLeg.rotation.x, 0, 8, dt);
        c.leftArm.rotation.x = THREE.MathUtils.damp(c.leftArm.rotation.x, 0, 8, dt);
        c.rightArm.rotation.x = THREE.MathUtils.damp(c.rightArm.rotation.x, 0, 8, dt);

        if (c.state === 'browsing') {
          c.browseTimer -= dt;
          if (c.browseTimer <= 0) {
            this.finishBrowsing(c);
          }
        } else if (c.state === 'queuing') {
          c.waitTimer += dt;
          if (c.waitTimer > c.maxWaitTime) {
            // Impatient customer leaves and drops satisfaction
            this.state.satisfaction = Math.max(10, this.state.satisfaction - 5);
            const qIdx = this.checkoutQueue.indexOf(c);
            if (qIdx >= 0) {
              this.checkoutQueue.splice(qIdx, 1);
              if (qIdx === 0) this.scannedForCurrentCustomer = 0;
            }
            this.sendCustomerToExit(c);
            this.notify('Müştəri çox gözlədiyi üçün mağazanı tərk etdi!');
          }
        }
      }
    }
  }

  private spawnCustomer(): void {
    const actor = createCompositeCustomer(`cust_${this.actorSeq++}`, this.textures.contactShadowMap);
    actor.maxWaitTime = 38;
    actor.group.position.set(-12.5, 0, 1.5);

    // Pick a stocked shelf target or default to shelf_1
    const browsePoints: Array<{ x: number; z: number }> = [
      { x: -1.8, z: -8.1 },
      { x: -1.8, z: -10.1 },
    ];
    if (this.state.upgrades.extra_shelf) browsePoints.push({ x: 0.65, z: -4.9 });
    if (this.state.upgrades.refrigerator) browsePoints.push({ x: -4.7, z: -10.4 });
    const browseTarget = browsePoints[Math.floor(Math.random() * browsePoints.length)];

    actor.state = 'entering';
    actor.waypoints = [
      { x: 0, z: -0.4 },
      { x: 0, z: -3.7 },
      browseTarget,
    ];
    this.scene.add(actor.group);
    this.customers.push(actor);
  }

  private onCustomerArrivedAtDestination(c: CustomerActor, idx: number): void {
    if (c.state === 'entering') {
      c.state = 'browsing';
      c.browseTimer = 2.2 + Math.random() * 1.5;
    } else if (c.state === 'leaving') {
      this.scene.remove(c.group);
      this.customers.splice(idx, 1);
    }
  }

  private finishBrowsing(c: CustomerActor): void {
    const wanted = 1 + Math.floor(Math.random() * 2);
    const itemsMap = new Map<ProductId, CheckoutItem>();
    for (let k = 0; k < wanted; k++) {
      const taken = takeRandomAvailableShelfItem(this.state);
      if (taken) {
        const existing = itemsMap.get(taken.productId);
        if (existing) existing.quantity += 1;
        else {
          itemsMap.set(taken.productId, {
            productId: taken.productId,
            quantity: 1,
            unitPrice: taken.unitPrice,
          });
        }
      }
    }

    if (itemsMap.size === 0) {
      // No stock available! Customer unhappy
      this.state.satisfaction = Math.max(10, this.state.satisfaction - 3);
      this.sendCustomerToExit(c);
      if (getTotalShelfStock(this.state) === 0) {
        this.notify('Rəflər boşdur! Müştəri məhsul tapmadan çıxdı.');
      }
      return;
    }

    this.world.updateShelfMeshes(this.state);
    c.cart = Array.from(itemsMap.values());
    c.carriedBoxMesh.visible = true;
    c.state = 'queuing';
    const queueIdx = this.checkoutQueue.length;
    this.checkoutQueue.push(c);
    c.waypoints = [{ x: -4.1 + queueIdx * 0.85, z: -3.7 }];
  }

  private sendCustomerToExit(c: CustomerActor): void {
    c.state = 'leaving';
    c.carriedBoxMesh.visible = false;
    c.waypoints = [
      { x: 0, z: -3.6 },
      { x: 0, z: -0.4 },
      { x: -13.0, z: 2.0 },
    ];
    // Shift remaining queue positions forward
    this.checkoutQueue.forEach((qc, qIdx) => {
      if (qc !== c) {
        qc.waypoints = [{ x: -4.1 + qIdx * 0.85, z: -3.7 }];
      }
    });
  }

  private spawnHighwayVehicle(startX?: number, dir?: number): void {
    const laneDir = dir ?? (Math.random() < 0.5 ? 1 : -1);
    const car = createCompositeVehicle(
      `car_${this.actorSeq++}`,
      pickRandomVehicleStyle(),
      pickRandomCarColor(),
      this.textures.contactShadowMap,
      false,
    );
    const x = startX ?? (laneDir > 0 ? -68 : 68);
    const z = laneDir > 0 ? 21.5 : 16.8;
    car.laneDir = laneDir;
    car.speed = 11 + Math.random() * 5;
    car.group.position.set(x, 0, z);
    car.group.rotation.y = laneDir > 0 ? Math.PI / 2 : -Math.PI / 2;
    this.scene.add(car.group);
    this.vehicles.push(car);
  }

  private spawnFuelingCustomerCar(pumpId: string): void {
    const sim = this.pumpsSim[pumpId];
    if (!sim || sim.car) return;

    const targetX = pumpId === 'pump_1' ? 0 : 8.8;
    const car = createCompositeVehicle(
      `fuelcar_${this.actorSeq++}`,
      pickRandomVehicleStyle(),
      pickRandomCarColor(),
      this.textures.contactShadowMap,
      true,
    );
    car.pumpId = pumpId;
    car.speed = 6.5;
    car.group.position.set(-22, 0, 14.5);
    car.group.rotation.y = Math.PI / 2;
    car.waypoints = [
      { x: -12, z: 8.0 },
      { x: targetX, z: 7.1 },
    ];

    sim.car = car;
    sim.status = 'waiting_car';
    sim.liters = 0;
    sim.targetLiters = car.targetFuelLiters;

    this.scene.add(car.group);
    this.vehicles.push(car);
  }

  private releaseCarFromPump(car: VehicleActor): void {
    car.state = 'leaving_pump';
    car.waypoints = [
      { x: 16, z: 8.2 },
      { x: 24, z: 16.8 },
      { x: 70, z: 21.5 },
    ];
  }

  private spawnCarWashCustomerCar(bayId: string): void {
    const wsim = this.washSim[bayId];
    if (!wsim || wsim.car) return;

    const targetX = bayId === 'wash_1' ? 14.6 : 19.6;
    const car = createCompositeVehicle(
      `washcar_${this.actorSeq++}`,
      pickRandomVehicleStyle(),
      pickRandomCarColor(),
      this.textures.contactShadowMap,
      true,
    );
    car.state = 'approaching_wash';
    car.washBayId = bayId;
    car.speed = 6.0;
    car.group.position.set(24, 0, 14.5);
    car.group.rotation.y = Math.PI;
    car.waypoints = [
      { x: 23.2, z: -11.5 },
      { x: targetX, z: -11.5 },
      { x: targetX, z: -6.5 },
    ];

    wsim.car = car;
    wsim.status = 'waiting_car';
    wsim.progress = 0;
    wsim.foamTimer = 0;

    this.scene.add(car.group);
    this.vehicles.push(car);
  }

  private releaseCarFromWash(car: VehicleActor): void {
    car.state = 'leaving_wash';
    const x = car.group.position.x;
    car.waypoints = [
      { x, z: 1.5 },
      { x: 22.0, z: 13.0 },
      { x: 70, z: 21.5 },
    ];
  }

  private updateVehicles(dt: number): void {
    this.trafficSpawnTimer -= dt;
    if (this.trafficSpawnTimer <= 0 && this.vehicles.length < 8) {
      this.spawnHighwayVehicle();
      this.trafficSpawnTimer = 2.6 + Math.random() * 2.5;
    }

    if (this.phase === 'playing') {
      this.fuelCarSpawnTimer -= dt;
      if (this.fuelCarSpawnTimer <= 0) {
        if (!this.pumpsSim.pump_1.car) {
          this.spawnFuelingCustomerCar('pump_1');
        } else if (this.state.upgrades.second_pump && !this.pumpsSim.pump_2.car) {
          this.spawnFuelingCustomerCar('pump_2');
        }
        this.fuelCarSpawnTimer = 9.5;
      }

      this.carWashSpawnTimer -= dt;
      if (this.carWashSpawnTimer <= 0) {
        if (!this.washSim.wash_1.car) {
          this.spawnCarWashCustomerCar('wash_1');
        } else if (this.state.upgrades.car_wash_expand && !this.washSim.wash_2.car) {
          this.spawnCarWashCustomerCar('wash_2');
        }
        this.carWashSpawnTimer = 11.5;
      }
    }

    const isDark = this.state.timeOfDay < 6.5 || this.state.timeOfDay > 18.5;

    for (let i = this.vehicles.length - 1; i >= 0; i--) {
      const v = this.vehicles[i];
      v.headlightsMat.emissiveIntensity = isDark ? 1.8 : 0.35;

      if (v.state === 'highway') {
        v.group.position.x += v.laneDir * v.speed * dt;
        for (const w of v.wheels) w.rotation.x += v.speed * dt * 1.4;
        if (Math.abs(v.group.position.x) > 74) {
          this.scene.remove(v.group);
          this.vehicles.splice(i, 1);
        }
      } else if (v.waypoints.length > 0) {
        const wp = v.waypoints[0];
        const dx = wp.x - v.group.position.x;
        const dz = wp.z - v.group.position.z;
        const dist = Math.hypot(dx, dz);
        if (dist < 0.35) {
          v.waypoints.shift();
          if (v.waypoints.length === 0) {
            if (v.state === 'approaching_pump' && v.pumpId) {
              v.state = 'at_pump';
              v.group.rotation.y = Math.PI / 2;
              const sim = this.pumpsSim[v.pumpId];
              if (sim) {
                sim.status = 'ready';
                this.notify('Avtomobil nasosa yaxınlaşdı! Yanacaq doldurun (E).');
              }
            } else if (v.state === 'approaching_wash' && v.washBayId) {
              v.state = 'at_wash';
              v.group.rotation.y = 0; // face +Z out of wash bay
              const wsim = this.washSim[v.washBayId];
              if (wsim) {
                wsim.status = 'ready';
                this.notify('Avtomobil avtoyumaya girdi! Yumağa başlayın (E).');
              }
            } else if (v.state === 'leaving_pump' || v.state === 'leaving_wash') {
              this.scene.remove(v.group);
              this.vehicles.splice(i, 1);
            }
          }
        } else {
          v.group.position.x += (dx / dist) * v.speed * dt;
          v.group.position.z += (dz / dist) * v.speed * dt;
          v.group.rotation.y = Math.atan2(dx, dz);
          for (const w of v.wheels) w.rotation.x += v.speed * dt * 1.4;
        }
      }
    }
  }

  private updatePumps(dt: number): void {
    let anyFueling = false;
    const flowRate = this.state.upgrades.pump_upgrade ? 8.5 : 4.5;

    for (const pid of ['pump_1', 'pump_2']) {
      const sim = this.pumpsSim[pid];
      if (!sim) continue;
      if (sim.status === 'fueling') {
        anyFueling = true;
        sim.liters = Math.min(sim.targetLiters, sim.liters + flowRate * dt);
        if (sim.liters >= sim.targetLiters) {
          sim.status = 'awaiting_payment';
          this.notify(`Nasos ${pid === 'pump_1' ? '1' : '2'} doldu! Ödənişi tamamlayın (E).`);
        }
      }
      this.world.updatePumpDisplay(
        pid,
        sim.liters,
        calculateFuelSaleTotal(sim.liters, this.state.fuelRetailPrice),
        this.state.fuelRetailPrice,
        sim.status === 'fueling'
          ? 'DOLDURULUR'
          : sim.status === 'awaiting_payment'
            ? 'ÖDƏNİŞ'
            : sim.status === 'ready'
              ? 'HAZIR'
              : 'BOŞ',
      );
    }
    this.sound.setFuelPumpSound(anyFueling);
  }

  private updateCarWashes(dt: number): void {
    const washRate = this.state.upgrades.car_wash_auto ? 24 : 12; // % per second
    const washPrice = calculateEffectiveCarWashPrice(this.state);

    for (const wid of ['wash_1', 'wash_2']) {
      const wsim = this.washSim[wid];
      const visual = this.world.carWashes[wid];
      if (!wsim || !visual) continue;

      if (wsim.status === 'washing') {
        wsim.progress = Math.min(100, wsim.progress + washRate * dt);
        // Spin car wash brushes visually
        visual.brushTop.rotation.x += dt * 7.5;
        visual.brushLeft.rotation.y += dt * 8.0;
        visual.brushRight.rotation.y -= dt * 8.0;

        wsim.foamTimer -= dt;
        if (wsim.foamTimer <= 0) {
          wsim.foamTimer = 0.35;
          const bx = visual.group.position.x;
          const bz = visual.group.position.z;
          this.spawnParticleBurst(bx, 1.5, bz, 4, 0x7dd3fc);
        }

        if (wsim.progress >= 100) {
          wsim.status = 'awaiting_payment';
          this.notify(`Avtoyuma boks ${wid === 'wash_1' ? '1' : '2'} hazır! Ödənişi alın (E).`);
        }
      }

      this.world.updateCarWashDisplay(
        wid,
        wsim.progress,
        washPrice,
        wsim.status === 'washing'
          ? 'YUYULUR'
          : wsim.status === 'awaiting_payment'
            ? 'ÖDƏNİŞ'
            : wsim.status === 'ready'
              ? 'HAZIR'
              : 'BOŞ',
      );
    }
  }

  private spawnParticleBurst(x: number, y: number, z: number, count: number, colorHex: number): void {
    for (let i = 0; i < count; i++) {
      const p = this.particles[this.particleCursor];
      this.particleCursor = (this.particleCursor + 1) % this.particleCount;
      p.active = true;
      p.x = x;
      p.y = y;
      p.z = z;
      p.vx = (Math.random() - 0.5) * 2.2;
      p.vy = 1.4 + Math.random() * 1.8;
      p.vz = (Math.random() - 0.5) * 2.2;
      p.life = 0;
      p.maxLife = 0.55 + Math.random() * 0.35;
      p.color = colorHex;
      this.particleMesh.setColorAt(this.particleCursor, _pColor.setHex(colorHex));
    }
    if (this.particleMesh.instanceColor) {
      this.particleMesh.instanceColor.needsUpdate = true;
    }
  }

  private updateParticles(dt: number): void {
    let dirty = false;
    for (let i = 0; i < this.particleCount; i++) {
      const p = this.particles[i];
      if (!p.active) continue;
      dirty = true;
      p.life += dt;
      if (p.life >= p.maxLife) {
        p.active = false;
        _mat4.makeScale(0, 0, 0);
        this.particleMesh.setMatrixAt(i, _mat4);
        continue;
      }
      p.vy -= 4.8 * dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;
      const s = 1 - p.life / p.maxLife;
      _mat4.makeTranslation(p.x, p.y, p.z);
      _mat4.scale(_vec3.set(s, s, s));
      this.particleMesh.setMatrixAt(i, _mat4);
    }
    if (dirty) {
      this.particleMesh.instanceMatrix.needsUpdate = true;
    }
  }

  private buildInteractionPrompt(): { text: string | null; key: string | null } {
    if (!this.currentTarget) return { text: null, key: null };
    const t = this.currentTarget;

    if (t.type === 'storage_crate' && t.productId) {
      const def = PRODUCTS[t.productId];
      const count = this.state.storageStock[t.productId] || 0;
      if (this.carriedProductId === t.productId) {
        return { text: `${def.nameAz} qutusunu anbara qaytar`, key: 'E' };
      }
      return { text: `${def.nameAz} qutusu götür (${count} ədəd anbarda)`, key: 'E' };
    }

    if (t.type === 'shelf') {
      const shelf = this.state.shelves[t.id];
      if (this.carriedProductId && this.carriedUnits > 0) {
        return {
          text: `${shelf?.nameAz ?? 'Rəf'}: ${PRODUCTS[this.carriedProductId].nameAz} düz`,
          key: 'E',
        };
      }
      return { text: `${shelf?.nameAz ?? 'Rəf'} (Doldurmaq üçün qutu götürün)`, key: null };
    }

    if (t.type === 'checkout') {
      const c = this.checkoutQueue[0];
      if (!c) return { text: 'Kassa (Müştəri gözlənilir)', key: null };
      const totalItems = c.cart.reduce((s, item) => s + item.quantity, 0);
      if (this.scannedForCurrentCustomer < totalItems) {
        return {
          text: `Məhsulu skan et (${this.scannedForCurrentCustomer}/${totalItems})`,
          key: 'E',
        };
      }
      const total = c.cart.reduce((s, item) => s + item.unitPrice * item.quantity, 0);
      return { text: `Nağd ödənişi qəbul et ($${total.toFixed(2)})`, key: 'E' };
    }

    if (t.type === 'pump') {
      const sim = this.pumpsSim[t.id];
      if (!sim) return { text: null, key: null };
      if (sim.status === 'ready') return { text: 'Yanacaq doldurmağa başla', key: 'E' };
      if (sim.status === 'fueling') {
        return {
          text: `Doldurulur: ${sim.liters.toFixed(1)} / ${sim.targetLiters.toFixed(0)} L`,
          key: null,
        };
      }
      if (sim.status === 'awaiting_payment') {
        const total = calculateFuelSaleTotal(sim.liters, this.state.fuelRetailPrice);
        return { text: `Yanacaq ödənişini al ($${total.toFixed(2)})`, key: 'E' };
      }
      return { text: 'Yanacaq nasosu (Avtomobil gözlənilir)', key: null };
    }

    if (t.type === 'car_wash') {
      const wsim = this.washSim[t.id];
      if (!wsim) return { text: null, key: null };
      if (wsim.status === 'ready') return { text: 'Maşını yumağa başla', key: 'E' };
      if (wsim.status === 'washing') {
        return { text: `Yuyulur: ${Math.round(wsim.progress)}%`, key: null };
      }
      if (wsim.status === 'awaiting_payment') {
        const price = calculateEffectiveCarWashPrice(this.state);
        return { text: `Avtoyuma ödənişini al ($${price.toFixed(2)})`, key: 'E' };
      }
      return { text: 'Avtoyuma boksu (Avtomobil gözlənilir)', key: null };
    }

    return { text: null, key: null };
  }

  public emitHud(): void {
    const prompt = this.buildInteractionPrompt();
    const frontCustomer = this.checkoutQueue[0];
    const checkoutTotal = frontCustomer
      ? frontCustomer.cart.reduce((s, i) => s + i.unitPrice * i.quantity, 0)
      : 0;

    let activePump: ActivePumpHud | null = null;
    for (const pid of ['pump_1', 'pump_2']) {
      const sim = this.pumpsSim[pid];
      if (sim && sim.status !== 'idle') {
        activePump = {
          pumpId: pid,
          status: sim.status,
          liters: sim.liters,
          targetLiters: sim.targetLiters,
          totalPrice: calculateFuelSaleTotal(sim.liters, this.state.fuelRetailPrice),
        };
        break;
      }
    }

    let activeCarWash: ActiveCarWashHud | null = null;
    const washPrice = calculateEffectiveCarWashPrice(this.state);
    for (const wid of ['wash_1', 'wash_2']) {
      const wsim = this.washSim[wid];
      if (wsim && wsim.status !== 'idle') {
        activeCarWash = {
          bayId: wid,
          status: wsim.status,
          progress: wsim.progress,
          price: washPrice,
        };
        break;
      }
    }

    const waitingPumpCount = Object.values(this.pumpsSim).filter(
      (p) => p.status === 'ready' || p.status === 'awaiting_payment',
    ).length;
    const waitingWashCount = Object.values(this.washSim).filter(
      (w) => w.status === 'ready' || w.status === 'awaiting_payment',
    ).length;

    this.onHudUpdate({
      money: this.state.money,
      level: this.state.level,
      dayCount: this.state.dayCount,
      timeFormatted: formatTimeOfDay(this.state.timeOfDay),
      isNight: this.state.timeOfDay < 6.5 || this.state.timeOfDay > 18.5,
      satisfaction: this.state.satisfaction,
      objectiveAz: getCurrentObjectiveAz(
        this.state,
        this.checkoutQueue.length,
        waitingPumpCount,
        waitingWashCount,
      ),
      carriedProductId: this.carriedProductId,
      carriedUnits: this.carriedUnits,
      interactionPromptAz: prompt.text,
      interactionKeyLabel: prompt.key,
      pointerLocked: this.pointerLocked,
      activePump,
      activeCarWash,
      checkout: {
        waitingCount: this.checkoutQueue.length,
        currentCustomerItems: frontCustomer ? frontCustomer.cart : [],
        scannedCount: this.scannedForCurrentCustomer,
        totalPrice: checkoutTotal,
      },
      notificationAz: this.notificationAz,
    });
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);
    this.unbindEvents();
    this.sound.dispose();
    this.world.dispose();
    this.textures.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
