import { initializeApp } from "firebase/app";
import {
  getAuth,
  GoogleAuthProvider,
  signInWithPopup,
  signOut,
  type User,
} from "firebase/auth";
import {
  getFirestore,
  doc,
  getDocFromServer,
  setDoc,
  addDoc,
  deleteDoc,
  collection,
  query,
  where,
  orderBy,
  limit,
  getDocs,
  serverTimestamp,
} from "firebase/firestore";
import firebaseConfig from "../firebase-applet-config.json";
import type { KnownPerson, SavedCapture, SurveillanceEvent } from "./types";

const app = initializeApp(firebaseConfig);
export const db = getFirestore(app, firebaseConfig.firestoreDatabaseId);
export const auth = getAuth(app);
const googleProvider = new GoogleAuthProvider();

export enum OperationType {
  CREATE = "create",
  UPDATE = "update",
  DELETE = "delete",
  LIST = "list",
  GET = "get",
  WRITE = "write",
}

export interface FirestoreErrorInfo {
  error: string;
  operationType: OperationType;
  path: string | null;
  authInfo: {
    userId?: string | null;
    email?: string | null;
    emailVerified?: boolean | null;
    isAnonymous?: boolean | null;
    tenantId?: string | null;
    providerInfo?: {
      providerId?: string | null;
      email?: string | null;
    }[];
  };
}

export function handleFirestoreError(
  error: unknown,
  operationType: OperationType,
  path: string | null
): never {
  const errInfo: FirestoreErrorInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: auth.currentUser?.uid,
      email: auth.currentUser?.email,
      emailVerified: auth.currentUser?.emailVerified,
      isAnonymous: auth.currentUser?.isAnonymous,
      tenantId: auth.currentUser?.tenantId,
      providerInfo:
        auth.currentUser?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email,
        })) || [],
    },
    operationType,
    path,
  };
  console.error("Firestore Error:", JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

export async function testConnection(): Promise<boolean> {
  try {
    await getDocFromServer(doc(db, "test", "connection"));
    return true;
  } catch (error) {
    if (error instanceof Error && error.message.includes("the client is offline")) {
      console.error("Please check your Firebase configuration (client offline).");
      return false;
    }
    return true;
  }
}

export async function signInWithGoogle() {
  return signInWithPopup(auth, googleProvider);
}

export async function signOutUser() {
  return signOut(auth);
}

export async function ensureUserProfile(user: User) {
  if (!user.emailVerified) return;
  const userPath = `users/${user.uid}`;
  try {
    const ref = doc(db, "users", user.uid);
    let exists = false;
    try {
      const snap = await getDocFromServer(ref);
      exists = snap.exists();
    } catch {
      exists = false;
    }
    const displayName = (user.displayName || user.email || "Operator").slice(0, 100);
    const email = (user.email || "operator@sentinel.cloud").slice(0, 200);
    if (!exists) {
      await setDoc(ref, {
        uid: user.uid,
        displayName,
        email,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    } else {
      await setDoc(
        ref,
        {
          displayName,
          email,
          updatedAt: serverTimestamp(),
        },
        { merge: true }
      );
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, userPath);
  }
}

export async function fetchKnownPeople(uid: string): Promise<KnownPerson[]> {
  const path = `users/${uid}/knownPeople`;
  try {
    const q = query(
      collection(db, path),
      where("ownerId", "==", uid),
      orderBy("createdAt", "desc"),
      limit(50)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => ({
      id: d.id,
      ...(d.data() as Omit<KnownPerson, "id">),
    }));
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function createKnownPerson(
  uid: string,
  payload: {
    name: string;
    batch: string;
    photoDataUrl: string;
    ageEstimate?: string;
    genderEstimate?: string;
  }
): Promise<string> {
  const path = `users/${uid}/knownPeople`;
  try {
    const docRef = await addDoc(collection(db, path), {
      ownerId: uid,
      name: payload.name.trim().slice(0, 100),
      batch: payload.batch.trim().slice(0, 64),
      photoDataUrl: payload.photoDataUrl.slice(0, 65000),
      ageEstimate: (payload.ageEstimate || "").slice(0, 24),
      genderEstimate: (payload.genderEstimate || "").slice(0, 24),
      createdAt: serverTimestamp(),
    });
    return docRef.id;
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, path);
  }
}

export async function removeKnownPerson(uid: string, personId: string) {
  const path = `users/${uid}/knownPeople/${personId}`;
  try {
    await deleteDoc(doc(db, `users/${uid}/knownPeople`, personId));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}

export async function fetchEvents(uid: string): Promise<SurveillanceEvent[]> {
  const path = `users/${uid}/events`;
  try {
    const q = query(
      collection(db, path),
      where("ownerId", "==", uid),
      orderBy("createdAt", "desc"),
      limit(100)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => ({
      id: d.id,
      ...(d.data() as Omit<SurveillanceEvent, "id">),
    }));
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function createSurveillanceEvent(
  uid: string,
  payload: Omit<SurveillanceEvent, "id" | "ownerId" | "createdAt">
): Promise<string> {
  const path = `users/${uid}/events`;
  try {
    const docRef = await addDoc(collection(db, path), {
      ownerId: uid,
      dateTime: payload.dateTime.slice(0, 32),
      date: payload.date.slice(0, 16),
      time: payload.time.slice(0, 16),
      event: payload.event.slice(0, 80),
      camera: payload.camera.slice(0, 32),
      personName: (payload.personName || "").slice(0, 100),
      batch: (payload.batch || "").slice(0, 64),
      trackId: (payload.trackId || "").slice(0, 32),
      species: (payload.species || "").slice(0, 48),
      ageEstimate: (payload.ageEstimate || "").slice(0, 24),
      genderEstimate: (payload.genderEstimate || "").slice(0, 24),
      confidence: (payload.confidence || "").slice(0, 16),
      arduinoValue: (payload.arduinoValue || "").slice(0, 64),
      savedPath: (payload.savedPath || "").slice(0, 240),
      createdAt: serverTimestamp(),
    });
    return docRef.id;
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, path);
  }
}

export async function fetchCaptures(uid: string): Promise<SavedCapture[]> {
  const path = `users/${uid}/captures`;
  try {
    const q = query(
      collection(db, path),
      where("ownerId", "==", uid),
      orderBy("createdAt", "desc"),
      limit(30)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => ({
      id: d.id,
      ...(d.data() as Omit<SavedCapture, "id">),
    }));
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function createSavedCapture(
  uid: string,
  payload: Omit<SavedCapture, "id" | "ownerId" | "createdAt" | "cutoutDataUrl">
): Promise<string> {
  const path = `users/${uid}/captures`;
  try {
    const docRef = await addDoc(collection(db, path), {
      ownerId: uid,
      camera: payload.camera.slice(0, 32),
      personName: payload.personName.slice(0, 100),
      batch: (payload.batch || "").slice(0, 64),
      status: payload.status,
      ageEstimate: (payload.ageEstimate || "").slice(0, 24),
      genderEstimate: (payload.genderEstimate || "").slice(0, 24),
      confidence: (payload.confidence || "").slice(0, 16),
      bodyDataUrl: payload.bodyDataUrl.slice(0, 65000),
      faceDataUrl: (payload.faceDataUrl || "").slice(0, 65000),
      createdAt: serverTimestamp(),
    });
    return docRef.id;
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, path);
  }
}

export async function removeSavedCapture(uid: string, captureId: string) {
  const path = `users/${uid}/captures/${captureId}`;
  try {
    await deleteDoc(doc(db, `users/${uid}/captures`, captureId));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}
