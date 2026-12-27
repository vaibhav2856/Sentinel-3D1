import { useCallback, useEffect, useState } from "react";
import { onAuthStateChanged, type User } from "firebase/auth";
import {
  auth,
  createKnownPerson,
  createSavedCapture,
  createSurveillanceEvent,
  ensureUserProfile,
  fetchCaptures,
  fetchEvents,
  fetchKnownPeople,
  removeKnownPerson,
  removeSavedCapture,
  signInWithGoogle,
  signOutUser,
  testConnection,
} from "./firebase";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { SurveillanceWorkspace } from "./components/SurveillanceWorkspace";
import { CloudApiView } from "./components/CloudApiView";
import type { KnownPerson, SavedCapture, SurveillanceEvent, TabKey } from "./types";

function SentinelApp() {
  const [view, setView] = useState<TabKey>("workspace");
  const [authReady, setAuthReady] = useState(false);
  const [user, setUser] = useState<User | null>(null);
  const [authError, setAuthError] = useState("");

  const [knownPeople, setKnownPeople] = useState<KnownPerson[]>([]);
  const [events, setEvents] = useState<SurveillanceEvent[]>([]);
  const [captures, setCaptures] = useState<SavedCapture[]>([]);
  const [syncLoading, setSyncLoading] = useState(false);

  useEffect(() => {
    void testConnection();
    const unsub = onAuthStateChanged(auth, (u) => {
      setUser(u);
      setAuthReady(true);
    });
    return unsub;
  }, []);

  const loadCloudData = useCallback(async (uid: string) => {
    setSyncLoading(true);
    try {
      const [pList, eList, cList] = await Promise.all([
        fetchKnownPeople(uid),
        fetchEvents(uid),
        fetchCaptures(uid),
      ]);
      setKnownPeople(pList);
      setEvents(eList);
      setCaptures(cList);
    } catch (err) {
      console.error("Failed loading cloud data:", err);
    } finally {
      setSyncLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!authReady) return;
    if (user && user.emailVerified) {
      void (async () => {
        await ensureUserProfile(user);
        await loadCloudData(user.uid);
      })();
    } else {
      setKnownPeople([]);
      setEvents([]);
      setCaptures([]);
    }
  }, [authReady, user, loadCloudData]);

  const handleAuthAction = async () => {
    setAuthError("");
    try {
      if (user) {
        await signOutUser();
      } else {
        await signInWithGoogle();
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Authentication failed.");
    }
  };

  const handleAddPerson = async (payload: {
    name: string;
    batch: string;
    photoDataUrl: string;
    ageEstimate?: string;
    genderEstimate?: string;
  }) => {
    if (user && user.emailVerified) {
      const id = await createKnownPerson(user.uid, payload);
      setKnownPeople((prev) => [{ id, ownerId: user.uid, ...payload }, ...prev]);
    } else {
      setKnownPeople((prev) => [
        { id: `local-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`, ownerId: "guest", ...payload },
        ...prev,
      ]);
    }
  };

  const handleDeletePerson = async (id: string) => {
    if (user && user.emailVerified && !id.startsWith("local-")) {
      await removeKnownPerson(user.uid, id);
    }
    setKnownPeople((prev) => prev.filter((p) => p.id !== id));
  };

  const handleRecordEvents = async (
    rows: Array<Omit<SurveillanceEvent, "id" | "ownerId" | "createdAt">>
  ) => {
    const created: SurveillanceEvent[] = [];
    for (const row of rows) {
      if (user && user.emailVerified) {
        const id = await createSurveillanceEvent(user.uid, row);
        created.push({ id, ownerId: user.uid, ...row });
      } else {
        created.push({
          id: `local-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          ownerId: "guest",
          ...row,
        });
      }
    }
    setEvents((prev) => [...created, ...prev].slice(0, 150));
  };

  const handleSaveCapture = async (
    capture: Omit<SavedCapture, "id" | "ownerId" | "createdAt">
  ) => {
    if (user && user.emailVerified) {
      const id = await createSavedCapture(user.uid, {
        camera: capture.camera,
        personName: capture.personName,
        batch: capture.batch,
        status: capture.status,
        ageEstimate: capture.ageEstimate,
        genderEstimate: capture.genderEstimate,
        confidence: capture.confidence,
        bodyDataUrl: capture.bodyDataUrl,
        faceDataUrl: capture.faceDataUrl,
      });
      setCaptures((prev) => [{ id, ownerId: user.uid, ...capture }, ...prev]);
    } else {
      setCaptures((prev) => [
        { id: `local-${Date.now()}`, ownerId: "guest", ...capture },
        ...prev,
      ]);
    }
  };

  const handleDeleteCapture = async (id: string) => {
    if (user && user.emailVerified && !id.startsWith("local-")) {
      await removeSavedCapture(user.uid, id);
    }
    setCaptures((prev) => prev.filter((c) => c.id !== id));
  };

  return (
    <div className="app-shell">
      <header className="sentinel-header">
        <div className="brand-lockup">
          <div className="brand-mark">◈</div>
          <div>
            <h1 className="sentinel-title">
              SENTINEL <span>3D</span>
            </h1>
            <div className="sentinel-subtitle">
              MULTI-SPECTRUM INTELLIGENT SURVEILLANCE
            </div>
          </div>
        </div>

        <div className="header-meta">
          <span className="header-dot" />
          <span>CLOUD ENGINE ONLINE</span>
          <span className="header-separator" />
          <button
            type="button"
            onClick={() => setView(view === "workspace" ? "api" : "workspace")}
            className="hover:text-[#66dfd2] transition-colors cursor-pointer whitespace-nowrap"
          >
            {view === "workspace" ? "REST API DOCS" : "SURVEILLANCE VIEW"}
          </button>
          <span className="header-separator" />
          <button
            type="button"
            onClick={() => void handleAuthAction()}
            className="hover:text-[#66dfd2] transition-colors cursor-pointer whitespace-nowrap"
          >
            {user ? `CLOUD SYNC (${user.displayName?.split(" ")[0] || "ON"}) · SIGN OUT` : "GOOGLE CLOUD SYNC"}
          </button>
        </div>
      </header>

      {authError && <p className="text-xs text-rose-400 mb-3">{authError}</p>}

      {view === "workspace" ? (
        <SurveillanceWorkspace
          knownPeople={knownPeople}
          events={events}
          captures={captures}
          loadingCloud={syncLoading}
          onAddPerson={handleAddPerson}
          onDeletePerson={handleDeletePerson}
          onRecordEvents={handleRecordEvents}
          onSaveCapture={handleSaveCapture}
          onDeleteCapture={handleDeleteCapture}
        />
      ) : (
        <CloudApiView />
      )}
    </div>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <SentinelApp />
    </ErrorBoundary>
  );
}
