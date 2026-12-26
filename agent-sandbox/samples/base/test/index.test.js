const test = require("node:test");
const assert = require("node:assert");
const { slugFor } = require("../src/index.js");

test("slugFor joins words with dashes", () => {
  assert.strictEqual(slugFor("Hello Wide World"), "hello-wide-world");
});
