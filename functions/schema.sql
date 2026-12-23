/* The table of the HourGlass demo's anonymous usage events (functions/api/event.js writes it).
   Applied once to the D1 database: wrangler d1 execute <database> --remote --file schema.sql
   Never stored: IP address, user agent, full referrer, query string. */
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY /* largest id + 1, so ids follow insert order; they restart from 1 only if the table empties */,
  ts INTEGER NOT NULL /* server ms */,
  v TEXT /* page build id */,
  sid TEXT NOT NULL /* random per page load, memory only */,
  type TEXT NOT NULL /* view|tab|play|listen|end|seek|baselines|leave|output|link */,
  tab TEXT,
  card TEXT,
  sys TEXT /* ours|prompt|truth|input|<baseline key>; link: paper|weights|code|paper_bottom|weights_bottom|code_bottom */,
  sec REAL,
  pos REAL,
  ref TEXT /* referrer hostname */,
  country TEXT,
  mobile INTEGER
);
