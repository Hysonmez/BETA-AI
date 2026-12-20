const fs=require('fs'),esp=require('esbuild'),read=f=>fs.readFileSync(f,'utf8');
const bundle=esp.buildSync({entryPoints:['src/main.js'],bundle:true,format:'iife',target:'es2021',minify:true,write:false,legalComments:'inline',charset:'utf8'});
const code=bundle.outputFiles[0].text.replace(/<\/script/ig,'<\\/script');
const html=read('src/shell.html').replace('@@STYLE@@',()=>read('src/ui.css')).replace('@@CODE@@',()=>code);
fs.mkdirSync('build',{recursive:true});
const page=html+'\n<!--\n'+read('node_modules/three/LICENSE')+'\n'+read('DMIAN-APACHE.txt')+'\n-->\n';

fs.writeFileSync('build/STABIL-3D.html',page);
fs.writeFileSync('build/STABIL-Hidro.html',page.replace('<html lang="tr">','<html lang="tr" data-sea-start>'));
