# Sentinel 3D Cloud — Security Invariants & Adversarial Spec

## 1. Data Invariants
1. Every document under `/users/{userId}` and its subcollections (`knownPeople`, `events`, `captures`) belongs strictly to `userId` (`request.auth.uid == userId` and `request.auth.token.email_verified == true`).
2. Document IDs (`userId`, `personId`, `eventId`, `captureId`) must match `^[a-zA-Z0-9_-]+$` and be <= 128 chars.
3. Every `create` verifies `ownerId == request.auth.uid`, `createdAt == request.time`, exact key allowlists (`hasAll` + `hasOnly`), and strict `.size()` bounds on every string.
4. `UserProfile` contains PII (`email`) and is strictly readable and writable only by the owner (`isOwner(userId)`).
5. `KnownPerson` and `SavedCapture` enforce `photoDataUrl` / `bodyDataUrl` <= 65000 chars so Firestore docs stay lightweight.

## 2. Dirty Dozen Payloads (Must Fail with PERMISSION_DENIED)
1. Unauthenticated read of `/users/u1/knownPeople/p1`.
2. Unverified email user writing `/users/u1/knownPeople/p1`.
3. Cross-user read: `u2` reading `/users/u1/events/e1`.
4. Cross-user write: `u2` creating `/users/u1/knownPeople/p1` with `ownerId: "u2"`.
5. Identity spoofing: `u1` creating `/users/u1/knownPeople/p1` with `ownerId: "u2"`.
6. Shadow field injection: `u1` creating `/users/u1/knownPeople/p1` with extra `isAdmin: true`.
7. Timestamp spoofing: `u1` creating `/users/u1/events/e1` with backdated `createdAt`.
8. Oversized string DoW: `u1` sending 200KB `photoDataUrl`.
9. Malformed document ID: `u1` targeting `/users/u1/events/bad$id`.
10. Invalid status enum on `SavedCapture`: `status: "hacked"`.
11. Immutable field mutation: updating `ownerId` or `createdAt` on `/users/u1`.
12. Blanket list scraping: `u2` listing `/users/u1/events`.
