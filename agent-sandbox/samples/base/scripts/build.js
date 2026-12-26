// Stands in for a bundler: many small reads and one write.
const fs = require("node:fs");
const path = require("node:path");

const root = path.join(__dirname, "..");
const parts = [];
for (const dir of ["src", "node_modules/slug-lite"]) {
  for (const f of fs.readdirSync(path.join(root, dir)).filter((f) => f.endsWith(".js"))) {
    parts.push(`// ${dir}/${f}\n` + fs.readFileSync(path.join(root, dir, f), "utf8"));
  }
}
fs.mkdirSync(path.join(root, "out"), { recursive: true });
fs.writeFileSync(path.join(root, "out", "bundle.js"), parts.join("\n"));
console.log(`built ${parts.length} modules`);
