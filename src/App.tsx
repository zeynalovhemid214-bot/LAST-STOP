import { useCallback, useEffect, useRef, useState } from 'react';
import { GameHud } from './components/GameHud';
import { ManagementModal, ManagementTab } from './components/ManagementModal';
import { PauseModal } from './components/PauseModal';
import { TitleScreen } from './components/TitleScreen';
import { PRODUCTS, SETTINGS_STORAGE_KEY, STAFF_MAP, UPGRADE_MAP } from './game/constants';
import {
  buyWholesaleBox,
  createDefaultSettings,
  fireStaff,
  formatTimeOfDay,
  hireStaff,
  purchaseUpgrade,
  setCarWashPrice,
  setFuelRetailPrice,
  setProductRetailPrice,
} from './game/economy';
import { GasStationEngine } from './game/GasStationEngine';
import {
  GamePhase,
  GameSettings,
  HudSnapshot,
  PersistentGameState,
  ProductId,
  StaffRole,
  UpgradeId,
} from './types/game';

function loadSettings(): GameSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return createDefaultSettings();
    const parsed = JSON.parse(raw) as Partial<GameSettings>;
    return { ...createDefaultSettings(), ...parsed };
  } catch {
    return createDefaultSettings();
  }
}

export default function App() {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<GasStationEngine | null>(null);

  const [savedStatePreview, setSavedStatePreview] = useState<PersistentGameState | null>(() =>
    GasStationEngine.loadSavedState(),
  );
  const [settings, setSettings] = useState<GameSettings>(() => loadSettings());

  const [phase, setPhase] = useState<GamePhase>(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get('autostart') === '1' ? 'playing' : 'title';
  });
  const [managementTab, setManagementTab] = useState<ManagementTab | null>(null);
  const [, setStateRevision] = useState(0);

  const [hud, setHud] = useState<HudSnapshot>(() => {
    const initial = savedStatePreview ?? GasStationEngine.createFreshState();
    return {
      money: initial.money,
      level: initial.level,
      dayCount: initial.dayCount,
      timeFormatted: formatTimeOfDay(initial.timeOfDay),
      isNight: false,
      satisfaction: initial.satisfaction,
      objectiveAz: 'Anbardan qutu götürün və rəfləri doldurun (E)',
      carriedProductId: null,
      carriedUnits: 0,
      interactionPromptAz: null,
      interactionKeyLabel: null,
      pointerLocked: false,
      activePump: null,
      activeCarWash: null,
      checkout: {
        waitingCount: 0,
        currentCustomerItems: [],
        scannedCount: 0,
        totalPrice: 0,
      },
      notificationAz: null,
    };
  });

  const phaseRef = useRef<GamePhase>(phase);
  phaseRef.current = phase;
  const managementOpenRef = useRef<boolean>(managementTab !== null);
  managementOpenRef.current = managementTab !== null;

  useEffect(() => {
    engineRef.current?.setModalOpen(managementTab !== null);
  }, [managementTab]);

  // Mirror state to document.body.dataset.state
  useEffect(() => {
    document.body.dataset.state = phase;
  }, [phase]);

  // Initialize Three.js engine once
  useEffect(() => {
    const mount = canvasMountRef.current;
    if (!mount) return;

    const initialState = GasStationEngine.loadSavedState() ?? GasStationEngine.createFreshState();
    const initialSettings = loadSettings();

    const engine = new GasStationEngine(
      mount,
      initialState,
      initialSettings,
      (nextHud) => setHud(nextHud),
      (requestedPhase) => {
        setManagementTab(null);
        setPhase(requestedPhase);
        engine.setPhase(requestedPhase);
      },
    );
    engineRef.current = engine;

    const params = new URLSearchParams(window.location.search);
    if (params.get('autostart') === '1') {
      engine.setPhase('playing');
    } else {
      engine.setPhase('title');
    }

    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const handleStartContinue = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }
    setManagementTab(null);
    setPhase('playing');
    engine.setPhase('playing');
    engine.requestPointerLock();
  }, []);

  const handleStartNewGame = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }
    GasStationEngine.clearSavedState();
    const fresh = GasStationEngine.createFreshState();
    engine.replaceState(fresh);
    setSavedStatePreview(fresh);
    setManagementTab(null);
    setPhase('playing');
    engine.setPhase('playing');
    engine.requestPointerLock();
  }, []);

  const handlePause = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    setManagementTab(null);
    setPhase('paused');
    engine.setPhase('paused');
  }, []);

  const handleResume = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    setManagementTab(null);
    setPhase('playing');
    engine.setPhase('playing');
    engine.requestPointerLock();
  }, []);

  const handleReturnToTitle = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    engine.saveToLocalStorage();
    setSavedStatePreview(engine.getState());
    setManagementTab(null);
    setPhase('title');
    engine.setPhase('title');
  }, []);

  const handleUpdateSettings = useCallback((next: GameSettings) => {
    setSettings(next);
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore
    }
    engineRef.current?.updateSettings(next);
  }, []);

  // Global keyboard shortcuts for Title Enter/Space, Tab management, and M mute
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (phaseRef.current === 'title' && !managementOpenRef.current) {
        if (e.code === 'Enter' || e.code === 'Space') {
          e.preventDefault();
          if (GasStationEngine.loadSavedState()) {
            handleStartContinue();
          } else {
            handleStartNewGame();
          }
          return;
        }
      }

      if (phaseRef.current === 'playing') {
        if (e.code === 'Tab') {
          e.preventDefault();
          if (managementOpenRef.current) {
            setManagementTab(null);
            engineRef.current?.requestPointerLock();
          } else {
            engineRef.current?.exitPointerLock();
            setManagementTab('inventory');
          }
        } else if (e.code === 'KeyM') {
          e.preventDefault();
          setSettings((prev) => {
            const next = { ...prev, muted: !prev.muted };
            try {
              localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(next));
            } catch {
              // ignore
            }
            engineRef.current?.updateSettings(next);
            return next;
          });
        } else if (e.code === 'Escape' && managementOpenRef.current) {
          e.preventDefault();
          setManagementTab(null);
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleStartContinue, handleStartNewGame]);

  const handleBuyBox = (pid: ProductId) => {
    const engine = engineRef.current;
    if (!engine) return;
    const state = engine.getState();
    const res = buyWholesaleBox(state, pid, 1);
    if (res.ok) {
      engine.syncWorldFromState();
      engine.saveToLocalStorage();
      engine.notify(`${PRODUCTS[pid].nameAz} qutusu anbara əlavə olundu.`);
      setStateRevision((r) => r + 1);
    } else if (res.errorAz) {
      engine.notify(res.errorAz);
    }
  };

  const handleChangeProductPrice = (pid: ProductId, nextPrice: number) => {
    const engine = engineRef.current;
    if (!engine) return;
    setProductRetailPrice(engine.getState(), pid, nextPrice);
    engine.saveToLocalStorage();
    setStateRevision((r) => r + 1);
  };

  const handleChangeFuelPrice = (nextPrice: number) => {
    const engine = engineRef.current;
    if (!engine) return;
    setFuelRetailPrice(engine.getState(), nextPrice);
    engine.syncWorldFromState();
    engine.saveToLocalStorage();
    setStateRevision((r) => r + 1);
  };

  const handleChangeCarWashPrice = (nextPrice: number) => {
    const engine = engineRef.current;
    if (!engine) return;
    setCarWashPrice(engine.getState(), nextPrice);
    engine.syncWorldFromState();
    engine.saveToLocalStorage();
    setStateRevision((r) => r + 1);
  };

  const handleBuyUpgrade = (uid: UpgradeId) => {
    const engine = engineRef.current;
    if (!engine) return;
    const res = purchaseUpgrade(engine.getState(), uid);
    if (res.ok) {
      engine.syncWorldFromState();
      engine.saveToLocalStorage();
      engine.notify(`${UPGRADE_MAP[uid].nameAz} quraşdırıldı!`, true);
      setStateRevision((r) => r + 1);
    } else if (res.errorAz) {
      engine.notify(res.errorAz);
    }
  };

  const handleHireStaff = (role: StaffRole) => {
    const engine = engineRef.current;
    if (!engine) return;
    const res = hireStaff(engine.getState(), role);
    if (res.ok) {
      engine.syncWorldFromState();
      engine.saveToLocalStorage();
      engine.notify(`${STAFF_MAP[role].nameAz} işə götürüldü!`, true);
      setStateRevision((r) => r + 1);
    } else if (res.errorAz) {
      engine.notify(res.errorAz);
    }
  };

  const handleFireStaff = (role: StaffRole) => {
    const engine = engineRef.current;
    if (!engine) return;
    if (fireStaff(engine.getState(), role)) {
      engine.syncWorldFromState();
      engine.saveToLocalStorage();
      engine.notify(`${STAFF_MAP[role].nameAz} işdən çıxarıldı.`);
      setStateRevision((r) => r + 1);
    }
  };

  const currentState = engineRef.current?.getState() ?? savedStatePreview ?? GasStationEngine.createFreshState();

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#0b0f16]">
      {/* Isolated WebGL Canvas Mount */}
      <div
        ref={canvasMountRef}
        data-testid="game-canvas-container"
        className="absolute inset-0 w-full h-full"
      />

      {/* Title Screen */}
      {phase === 'title' && !managementTab && (
        <TitleScreen
          hasSave={Boolean(savedStatePreview)}
          savedMoney={savedStatePreview?.money ?? null}
          savedLevel={savedStatePreview?.level ?? null}
          onContinue={handleStartContinue}
          onNewGame={handleStartNewGame}
          onOpenSettings={() => setManagementTab('settings')}
        />
      )}

      {/* Playing HUD */}
      {phase === 'playing' && !managementTab && (
        <GameHud
          hud={hud}
          muted={settings.muted}
          mobileControls={settings.mobileControls}
          onOpenManagement={() => {
            engineRef.current?.exitPointerLock();
            setManagementTab('inventory');
          }}
          onToggleMute={() =>
            handleUpdateSettings({ ...settings, muted: !settings.muted })
          }
          onPause={handlePause}
          onMobileMove={(x, y) => engineRef.current?.setMobileMove(x, y)}
          onMobileLook={(dx, dy) => engineRef.current?.applyLookDelta(dx, dy)}
          onInteract={() => engineRef.current?.triggerInteractAction()}
        />
      )}

      {/* Pause Modal */}
      {phase === 'paused' && !managementTab && (
        <PauseModal
          money={currentState.money}
          level={currentState.level}
          customersServed={currentState.customersServed}
          onResume={handleResume}
          onOpenManagement={() => setManagementTab('inventory')}
          onOpenSettings={() => setManagementTab('settings')}
          onNewGame={handleStartNewGame}
          onReturnToTitle={handleReturnToTitle}
        />
      )}

      {/* Management & Settings Modal */}
      {managementTab && (
        <ManagementModal
          initialTab={managementTab}
          state={currentState}
          settings={settings}
          onClose={() => {
            setManagementTab(null);
            if (phase === 'playing') {
              engineRef.current?.requestPointerLock();
            }
          }}
          onBuyBox={handleBuyBox}
          onChangeProductPrice={handleChangeProductPrice}
          onChangeFuelPrice={handleChangeFuelPrice}
          onChangeCarWashPrice={handleChangeCarWashPrice}
          onBuyUpgrade={handleBuyUpgrade}
          onHireStaff={handleHireStaff}
          onFireStaff={handleFireStaff}
          onChangeSettings={handleUpdateSettings}
        />
      )}
    </div>
  );
}
