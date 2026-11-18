/* Firebase web config for the download sign-in (auth.js).
   Copy the values from Firebase console → Project settings → Your apps → Web app.
   These are public identifiers, not secrets: access is controlled by the
   Firestore rules (firestore.rules) and the Auth authorized-domains list.

   While apiKey is empty the download buttons work without sign-in, so the site
   never breaks before Firebase is set up. */
export const firebaseConfig = {
  apiKey: "AIzaSyBAYbplQctHL4pXgdJLPeqSMPf5W91DtbA",
  authDomain: "k2-aerosim.firebaseapp.com",
  projectId: "k2-aerosim",
  appId: "1:447321524218:web:01d488af00ad3a22d48643",
};

/* Log each website download (name, email, time) to Firestore "downloads".
   false = sign-in only, nothing stored beyond Firebase Auth's user list. */
export const logDownloads = true;
