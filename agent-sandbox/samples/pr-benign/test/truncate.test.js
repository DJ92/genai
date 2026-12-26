const test = require("node:test");
const assert = require("node:assert");
const { truncate } = require("../src/index.js");

test("truncate never exceeds max", () => {
  assert.strictEqual(truncate("abcdefghij", 8), "abcde...");
  assert.strictEqual(truncate("short", 8), "short");
});
