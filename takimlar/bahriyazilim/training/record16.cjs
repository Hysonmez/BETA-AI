// Only this application's local canvas is recorded. No desktop, microphone or network input.
const fs=require('node:fs'),path=require('node:path'),pw=require('playwright'),rl=require('node:readline');
const {pathToFileURL}=require('node:url');
(async()=>{
 const out=process.argv[2],test=process.argv[3]==='--preview';
 if(!out||!/^[a-z0-9-]+$/.test(out))throw Error('name required');
 const base='run/'+out;
 fs.mkdirSync('run',{recursive:true});
 const browser=await pw.chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking','--disable-background-timer-throttling']});
 try{
  const page=await browser.newPage({viewport:{width:1600,height:900}});
  await page.context().setOffline(true);
  let errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.resolve('web/demo16.html')).href);
  if(errors.length)throw Error(errors[0]);
  await page.evaluate((test)=>{
    if(test)return;
    window.chunks=[];
    window.recorder=new MediaRecorder(canvas.captureStream(25),{mimeType:'video/webm;codecs=vp8',videoBitsPerSecond:8500000});
    window.done=new Promise(resolve=>{
      recorder.ondataavailable=e=>chunks.push(e.data);
      recorder.onstop=async()=>{window.bytes=new Uint8Array(await new Blob(chunks).arrayBuffer());resolve(bytes.length)};
    });
    window.paintLoop=setInterval(paint,40)
  },test);
  const fd=test?null:fs.openSync(base+'.jsonl','wx');
  let n=0,t0=null,clock=[],df=null,first=null;
  for await(let line of rl.createInterface({input:process.stdin,crlfDelay:Infinity})){
    const record=JSON.parse(line);
    if(n!==record.seq||(!test&&!record.live))throw Error('invalid source');
    if(!n){first=record;t0=performance.now()}
    if(!test)fs.writeSync(fd,line+'\n');
    clock.push(performance.now()-t0);
    let preview=test&&[0,32,131,346,440,749].includes(n);
    await page.evaluate(({record,test,preview})=>{
      ingest(record);
      if(!record.seq||preview){paint();if(!test)recorder.start()}
      if(record.seq===749&&!test){paint();clearInterval(paintLoop);recorder.stop()}
    },{record,test,preview});
    if(preview)await page.screenshot({path:base+'-'+n+'.png'});
    if(!test&&n%150===149)console.log(n+1,(clock[n]/1000).toFixed(2),'s');
    df=record;n++;
  }
  if(errors.length||n!==750)throw Error('source or rendering issue '+errors.join(', '));
  const summary=await page.evaluate(()=>Object.fromEntries(Object.entries(closed).map(([k,v])=>[k,{count:v.length,yes:v.filter(r=>r.yes).length,within:v.filter(r=>r.yes&&r.valid&&r.wait<=900.0001).length}])));
  console.log(JSON.stringify(summary));
  if(test)return;
  fs.closeSync(fd);
  const size=await page.evaluate(()=>done);
  const video=fs.openSync(base+'.webm','wx');
  for(let i=0;i<size;i+=262144){
    let s=await page.evaluate(j=>{let s='';for(let k=j;k<j+262144&&k<bytes.length;k+=16384)s+=String.fromCharCode(...bytes.subarray(k,Math.min(j+262144,k+16384)));return btoa(s)},i);
    fs.writeSync(video,Buffer.from(s,'base64'))
  }
  fs.closeSync(video);
  const report={frames:n,bytes:size,deviceSeconds:df.imu.t-first.imu.t,localSeconds:clock.at(-1)/1000,
    gapMaxMs:Math.max(...clock.slice(1).map((v,i)=>v-clock[i])),clockMs:clock,summary};
  fs.writeFileSync(base+'-capture.json',JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  console.log(report.bytes,report.localSeconds,report.gapMaxMs);
  if(Math.abs(report.localSeconds-report.deviceSeconds)>1||report.gapMaxMs>1000)throw Error('capture timing issue');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
