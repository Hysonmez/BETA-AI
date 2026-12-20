// Local renderer for the STABIL canvas. Only its own canvas is encoded.
const fs=require('fs'),pw=require('playwright'),rl=require('readline');
(async()=>{
 fs.mkdirSync("run",{recursive:true});const preview=process.argv[2]==='--preview', base='run/'+(preview?'preview':'take');
 const browser=await pw.chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking','--disable-background-timer-throttling']});
 try{
 const page=await browser.newPage({viewport:{width:1600,height:900}});
 await page.context().setOffline(true);
 const err=[];page.on('pageerror',e=>err.push(e.message));
 await page.goto('file://'+process.cwd()+'/web/demo10.html');
 await page.evaluate((p)=>{
    preview=p;
    window.chunks=[];
    const mimeType='video/webm;codecs=vp8';
    window.rec=new MediaRecorder(canvas.captureStream(25),{mimeType,videoBitsPerSecond:6000000});
    window.done=new Promise(resolve=>{rec.ondataavailable=e=>chunks.push(e.data);rec.onstop=async()=>{let b=new Blob(chunks);window.bytes=new Uint8Array(await b.arrayBuffer());resolve(bytes.length)}});
 },preview);
 if(preview){
   const records=JSON.parse(fs.readFileSync('run/preview.json'));
   await page.evaluate(rows=>{preview=true;for(let r of rows){ingest(r)}stamp=performance.now();started=stamp-26000;paint();rec.start()},records);
   await page.screenshot({path:base+'.png'});await page.waitForTimeout(1600);
 }else{
   const records=rl.createInterface({input:process.stdin,crlfDelay:Infinity});
   const log=fs.openSync(base+'.jsonl','wx');let n=0;
   for await(let line of records){
     let data=JSON.parse(line);fs.writeSync(log,line+'\n');
     await page.evaluate(r=>{ingest(r);if(r.seq===1){paint();rec.start()}},data);
     if(++n%100===0)console.log(n,data.t);
   }
   fs.closeSync(log);
   if(n<730||n>780)throw Error('Short feed');
 }
 const size=await page.evaluate(()=>{rec.stop();return done});
 const fd=fs.openSync(base+'.webm',preview?'w':'wx');
 for(let i=0;i<size;i+=262144){
    let chunk=await page.evaluate(j=>{let s='';for(let k=j;k<j+262144&&k<bytes.length;k+=16384)s+=String.fromCharCode(...bytes.subarray(k,k+16384));return btoa(s)},i);
    fs.writeSync(fd,Buffer.from(chunk,'base64'));
 }
 fs.closeSync(fd);console.log(size,'bytes',err.slice(0,2));if(err.length)throw Error('Rendering issue');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
