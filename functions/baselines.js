/* The baseline systems on the page: the stems of their audio files (audio/<tab>/<card>/<stem>.<ext>),
 * which functions/api/event.js accepts besides prompt, ours, truth and input. The build writes this file
 * into the site from the page's audio; the copy in the source tree lists none. */
export const BASELINES = [
  "cosyvoice2_0.5b",
  "cosyvoice3_0.5b",
  "f5_tts",
  "maskgct",
  "moss_tts_8b_clone",
  "moss_tts_8b_continuation",
  "moss_tts_local_1.7b_clone",
  "moss_tts_local_1.7b_continuation",
  "omnivoice",
  "qwen3_tts_1.7b",
  "raon_0.3b",
  "raon_1b",
  "s2_pro",
  "voxcpm_0.5b_raw",
  "zipvoice_raw"
];
