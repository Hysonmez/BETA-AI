const pw=require('playwright');
(async()=>{
const browser=await pw.chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking']})
try{
 for(const width of [1440,375]){
  const page=await browser.newPage({viewport:{width,height:1020}});
  await page.context().setOffline(true);
  const errors=[];page.on('pageerror',e=>errors.push(e.message))
  await page.goto('file://'+process.cwd()+'/STABIL-V10.html');
  await page.screenshot({path:'run/overview'+width+'.png',fullPage:true});
  for(let v of ['all','later','prior','fresh']){
   await page.selectOption('#group',v);
   for(let f of ['wrong','added','miss','all']){
    await page.selectOption('#filter',f);await page.click('#prev');await page.click('#next');
    if(await page.evaluate(()=>document.body.scrollWidth>innerWidth||document.querySelectorAll('.chosen').length!==1||/NaN|undefined/.test(document.body.innerText)))throw Error(width+' '+f);
   }
  }
  if(errors.length)throw Error(errors.join());console.log(width,'OK');await page.close()
 }
}finally{await browser.close()}
})()
