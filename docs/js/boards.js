// Gaze "apps" for the 3x3 grid: a talk board that speaks everyday phrases and a two-step keyboard.
// The 3x3 grid matches what browser gaze tracking can hit reliably, so every target is one ninth
// of the screen. A tile is chosen with a long blink or by looking at it (dwell).

const P = (icon, en, ar, extra = {}) => ({ icon, label: { en, ar }, say: { en, ar }, ...extra });

export const TALK_PAGES = [
  [
    P("👍", "Yes", "نعم"), P("🆘", "I need help", "أحتاج مساعدة", { urgent: true }), P("👎", "No", "لا"),
    P("💧", "I'm thirsty", "أنا عطشان"), P("🍽️", "I'm hungry", "أنا جوعان"), P("🤕", "I'm in pain", "أشعر بألم"),
    P("🚻", "I need the bathroom", "أريد الذهاب إلى الحمام"), P("🙏", "Thank you", "شكراً"),
    { icon: "➡️", label: { en: "More phrases", ar: "عبارات أخرى" }, page: 1 },
  ],
  [
    P("👋", "Hello", "مرحباً"), P("☀️", "Good morning", "صباح الخير"), P("📞", "Please call my family", "اتصلوا بعائلتي من فضلكم"),
    P("🥶", "I'm cold", "أشعر بالبرد"), P("🥵", "I'm hot", "أشعر بالحر"), P("😴", "I'm tired", "أنا متعب"),
    P("💡", "Please turn off the light", "أطفئوا الضوء من فضلكم"), P("❤️", "I love you", "أحبك"),
    { icon: "⬅️", label: { en: "Back", ar: "رجوع" }, page: 0 },
  ],
];

const GROUPS = ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY", "Z.,?!"];
export function keyboardTiles(group) {
  if (group == null) {
    return [
      ...GROUPS.slice(0, 3).map((g, i) => ({ icon: "", label: { en: g.split("").join(" ") }, group: i, big: true })),
      ...GROUPS.slice(3).map((g, i) => ({ icon: "", label: { en: g.split("").join(" ") }, group: i + 3, big: true })),
      { icon: "␣", label: { en: "Space" }, key: " " },
      { icon: "⌫", label: { en: "Delete" }, del: true },
      { icon: "🔊", label: { en: "Speak" }, speak: true },
    ];
  }
  const letters = GROUPS[group].split("").map((c) => ({ icon: "", label: { en: c }, key: c, huge: true }));
  const extra = group === 5 ? [{ icon: "🧹", label: { en: "Clear all" }, clear: true }] : [{ icon: "␣", label: { en: "Space" }, key: " " }];
  const tiles = [...letters, ...extra, { icon: "⌫", label: { en: "Delete" }, del: true }];
  while (tiles.length < 8) tiles.push({ empty: true });
  tiles.push({ icon: "⬅️", label: { en: "Back" }, back: true });
  return tiles;
}

// ------------------------------------------------------------------ speech
let audioCtx;
export function beep() {
  try {
    audioCtx = audioCtx || new AudioContext();
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.type = "sine"; o.frequency.value = 880; g.gain.value = 0.15;
    o.connect(g).connect(audioCtx.destination); o.start();
    o.frequency.setValueAtTime(660, audioCtx.currentTime + 0.18);
    o.stop(audioCtx.currentTime + 0.4);
  } catch (e) { /* audio not available */ }
}
export function speak(text, lang = "en", times = 1) {
  if (!("speechSynthesis" in window) || !text.trim()) return false;
  speechSynthesis.cancel();
  const code = lang === "ar" ? "ar-SA" : "en-US";
  const voices = speechSynthesis.getVoices().filter((v) => v.lang.toLowerCase().startsWith(lang));
  const voice = voices.find((v) => v.localService) || voices[0];   // prefer voices that run on this computer
  for (let i = 0; i < times; i++) {
    const u = new SpeechSynthesisUtterance(text);
    u.lang = code; if (voice) u.voice = voice; u.rate = 0.95;
    speechSynthesis.speak(u);
  }
  return !!voice || lang === "en";
}
export function hasVoice(lang) {
  return "speechSynthesis" in window && speechSynthesis.getVoices().some((v) => v.lang.toLowerCase().startsWith(lang));
}
