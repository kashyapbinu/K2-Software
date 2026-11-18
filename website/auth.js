/* Download sign-in (soft gate).
   Links marked data-gated open a "Sign in with Google" dialog first; once
   signed in, the click goes through to the link and (if logDownloads) one
   record {uid, email, name, page, at} is added to Firestore "downloads".
   The installer itself stays public on GitHub Releases — this gates the
   website button only, by design.

   Fails open: with no config, or if the Firebase scripts can't load, the
   links behave as plain downloads. */
import { firebaseConfig, logDownloads } from "./firebase-config.js";

const SDK = "https://www.gstatic.com/firebasejs/10.12.2/";
const links = Array.from(document.querySelectorAll("a[data-gated]"));

let auth = null, fb = null, db = null, fs = null;
let user = null, pendingHref = null;

/* ── dialog ── */
const modal = document.createElement("div");
modal.className = "auth-modal";
modal.hidden = true;
modal.innerHTML = `
  <div class="auth-backdrop" data-close></div>
  <div class="auth-card" role="dialog" aria-modal="true" aria-labelledby="auth-title">
    <button class="auth-x" type="button" aria-label="Close" data-close>&times;</button>
    <span class="kicker">ONE STEP</span>
    <h3 id="auth-title">Sign in to download</h3>
    <p class="auth-sub">K2 AeroSim stays free. Signing in lets us see who uses it,
      so we know which teams to build for.</p>
    <button class="btn btn-primary btn-big auth-google" type="button">
      <svg width="20" height="20" viewBox="0 0 48 48" aria-hidden="true"><path fill="#FFC107" d="M43.6 20.5H42V20H24v8h11.3C33.7 32.7 29.2 36 24 36c-6.6 0-12-5.4-12-12s5.4-12 12-12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 12.9 4 4 12.9 4 24s8.9 20 20 20 20-8.9 20-20c0-1.3-.1-2.4-.4-3.5z"/><path fill="#FF3D00" d="M6.3 14.7l6.6 4.8C14.7 15.1 19 12 24 12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 16.3 4 9.7 8.3 6.3 14.7z"/><path fill="#4CAF50" d="M24 44c5.2 0 9.9-2 13.4-5.2l-6.2-5.2C29.2 35.1 26.7 36 24 36c-5.2 0-9.6-3.3-11.3-7.9l-6.5 5C9.5 39.6 16.2 44 24 44z"/><path fill="#1976D2" d="M43.6 20.5H42V20H24v8h11.3c-.8 2.2-2.2 4.2-4.1 5.6l6.2 5.2C37 39.2 44 34 44 24c0-1.3-.1-2.4-.4-3.5z"/></svg>
      Continue with Google
    </button>
    <p class="auth-err" role="alert" hidden></p>
    <p class="auth-fine">We keep your name and email and the time you downloaded.
      Nothing else, never shared. Prefer not to sign in? The installer is also on
      <a href="https://github.com/kashyapbinu/K2-Software/releases/latest" target="_blank" rel="noopener">GitHub Releases</a>.</p>
  </div>`;
document.body.appendChild(modal);

const errEl = modal.querySelector(".auth-err");
const googleBtn = modal.querySelector(".auth-google");

function openModal(href) {
  pendingHref = href;
  errEl.hidden = true;
  modal.hidden = false;
  document.documentElement.classList.add("auth-open");
  googleBtn.focus();
}
function closeModal() {
  modal.hidden = true;
  pendingHref = null;
  document.documentElement.classList.remove("auth-open");
}
modal.addEventListener("click", (e) => { if (e.target.closest("[data-close]")) closeModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !modal.hidden) closeModal(); });

/* ── "Signed in as … · Sign out" under each gated button row ── */
const statusEls = links.map((a) => {
  const row = a.closest(".dl-actions") || a.parentElement;
  let el = row.nextElementSibling;
  if (!el || !el.classList.contains("auth-status")) {
    el = document.createElement("p");
    el.className = "auth-status";
    el.hidden = true;
    row.after(el);
  }
  return el;
});
function renderStatus() {
  for (const el of statusEls) {
    if (!user) { el.hidden = true; el.textContent = ""; continue; }
    el.hidden = false;
    el.innerHTML = "";
    el.append("Signed in as ");
    const b = document.createElement("strong");
    b.textContent = user.email || user.displayName || "you";
    el.append(b, " · ");
    const out = document.createElement("button");
    out.type = "button";
    out.className = "auth-signout";
    out.textContent = "Sign out";
    out.addEventListener("click", () => fb.signOut(auth));
    el.append(out);
  }
}

/* ── download ── */
async function record(page) {
  if (!logDownloads || !db || !user) return;
  try {
    await Promise.race([
      fs.addDoc(fs.collection(db, "downloads"), {
        uid: user.uid,
        email: user.email || "",
        name: user.displayName || "",
        page,
        at: fs.serverTimestamp(),
      }),
      new Promise((r) => setTimeout(r, 2500)), // never hold the download hostage
    ]);
  } catch (e) { console.warn("[k2-auth] download not logged:", e); }
}
async function go(href) {
  await record(location.pathname.split("/").pop() || "index.html");
  location.href = href;
}

googleBtn.addEventListener("click", async () => {
  if (!auth) return;
  errEl.hidden = true;
  googleBtn.disabled = true;
  try {
    const cred = await fb.signInWithPopup(auth, new fb.GoogleAuthProvider());
    user = cred.user;
    const href = pendingHref;
    closeModal();
    if (href) await go(href);
  } catch (e) {
    if (e && e.code !== "auth/popup-closed-by-user" && e.code !== "auth/cancelled-popup-request") {
      errEl.textContent = e.code === "auth/popup-blocked"
        ? "Your browser blocked the sign-in window. Allow pop-ups for this site and try again."
        : "Sign-in failed. Please try again.";
      errEl.hidden = false;
      console.warn("[k2-auth]", e);
    }
  } finally {
    googleBtn.disabled = false;
  }
});

/* ── boot: links stay plain downloads until Firebase is ready ── */
async function boot() {
  if (!firebaseConfig.apiKey || !links.length) return;
  try {
    const [app, authMod] = await Promise.all([
      import(SDK + "firebase-app.js"),
      import(SDK + "firebase-auth.js"),
    ]);
    fb = authMod;
    const fbApp = app.initializeApp(firebaseConfig);
    auth = fb.getAuth(fbApp);
    if (logDownloads) {
      fs = await import(SDK + "firebase-firestore.js");
      db = fs.getFirestore(fbApp);
    }
  } catch (e) {
    console.warn("[k2-auth] Firebase unavailable, downloads left open:", e);
    return;
  }
  fb.onAuthStateChanged(auth, (u) => { user = u; renderStatus(); });
  for (const a of links) {
    a.addEventListener("click", (e) => {
      if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault();
      if (user) go(a.href); else openModal(a.href);
    });
  }
}
boot();
