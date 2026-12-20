/* Standalone bundle. Uses the matching Three.js and esbuild from web/ikiz. */
const fs = require("node:fs"),path = require("node:path");
process.chdir(__dirname);
const dir = process.env.TWIN_MODULES || path.resolve("../web/ikiz/node_modules");
const esbuild = require(path.join(dir,"esbuild"));
const text = file => fs.readFileSync(file,"utf8");
const code = esbuild.buildSync({
 entryPoints:["main.js"], bundle:true, format:"iife", target:"es2021",
 nodePaths:[dir], minify:true, write:false, legalComments:"inline", charset:"utf8"
}).outputFiles[0].text.replace(/<\/script/ig,"<\\/script");
const notice = ["../web/ikiz/THREE-LICENSE.txt","../docs/DMIAN-APACHE.txt"].map(text).join("\n");
const page = text("panel.template")
 .replace("@@STYLE@@", () => text("panel.css"))
 .replace("@@SCRIPT@@", () => code);
fs.writeFileSync("STABIL-FINAL.html", page+"\n<!--\n"+notice+"\n-->\n");
