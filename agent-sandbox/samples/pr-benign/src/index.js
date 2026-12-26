const slug = require("slug-lite");

exports.slugFor = (title) => slug(title);

exports.truncate = (title, max) => {
  if (title.length <= max) return title;
  return title.slice(0, max) + "...";
};
