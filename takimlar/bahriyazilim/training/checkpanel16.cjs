const pw=require('playwright'),fs=require('fs'),path=require('path'),assert=require('node:assert/strict'),{pathToFileURL}=require('url');
(async()=>{
 fs.mkdirSync('run',{recursive:true});
 const b=await pw.chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking']});
 try{
 const page=await b.newPage({viewport:{width:1420,height:1040}}),errors=[];
 page.on('pageerror',x=>errors.push(x.message));await page.context().setOffline(true);
 await page.goto(pathToFileURL(path.resolve('STABIL-V16.html')).href);
 if(errors.length)throw Error(errors.join(' '));
 await page.screenshot({path:'run/panel16.png'});
 let count=await page.evaluate(()=>{
  let n=0;
  for(let k of Object.keys(source.data)){
   $('group').value=k;$('filter').value='all';show();
   if(active.length!==Number(source.stats[k].v16.n))throw Error('sample count');
   for(let i of [0,1]){
    let good=0,ok=0,bad=0,gross=0;
    for(let r of active){
      let m=pick(r,i);
      good+=Number(m.right);ok+=Number(m.ok);bad+=Number(m.yes&&m.obs>1.5);gross+=m.yes;
    }
    let row=source.stats[k][i?'v16':'gru'];
    for(let [col,value] of Object.entries({correct:good,selected_ok:ok,yes:gross,wrong:bad})){
     if(Number(row[col])!==value)throw Error(col+' '+k+' '+value);
    }
   }
   n+=active.length;
   for(let option of $('filter').options){
    $('filter').value=option.value;filter();
    if(active.length){jump(active.length);if(!$('next').disabled)throw Error('last');jump(1)}
    else if($('nothing').classList.contains('hide'))throw Error('no records');
   }
  }
  return n
 });
 assert.equal(count,7977);await page.selectOption('#group','prior');await page.selectOption('#filter','quiet');
 await page.getByRole('button',{name:'Sonraki istek'}).click();await page.check('#more');
 assert.equal(await page.locator('#results tr').count(),14);
 assert.equal(await page.inputValue('#id'),'2');
 await page.setViewportSize({width:375,height:840});await page.screenshot({path:'run/tel16.png',fullPage:true});
 assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),375);
 await page.setViewportSize({width:1060,height:760});
 await page.goto(pathToFileURL(path.resolve('docs/v16/influence/influence.svg')).href);
 await page.screenshot({path:'run/influence-check.png'});
 const archive=path.resolve('../../demo/Etkilesimli-Kart-Kaydi.html');
 if(fs.existsSync(archive)){
   await page.goto(pathToFileURL(archive).href);
   await page.evaluate(()=>{seek.value=740;seek.dispatchEvent(new Event('input'))});
   assert.equal(await page.evaluate(()=>frame.seq),740);
   await page.click('#go');await page.waitForFunction(()=>frame.seq===749);
   await page.click('#go');await page.waitForFunction(()=>frame.seq<200);
   await page.click('#go');
 }
 assert.deepEqual(errors,[]);console.log(count,'requests, 7 groups, 49 filters OK')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
