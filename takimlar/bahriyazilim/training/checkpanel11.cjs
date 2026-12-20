const pw=require('playwright');
(async()=>{
 const browser=await pw.chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking']});
 try{
 for(const width of [1400,375]){
  const page=await browser.newPage({viewport:{width,height:1050}});
  await page.context().setOffline(true);
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('file://'+process.cwd()+'/STABIL-V11.html');
  await page.screenshot({path:'run/v11-'+width+'.png',fullPage:true});
  for(const [f,n] of [['all',182],['bad',39],['good',104],['tie',39]]){
    await page.selectOption('#filter',f);
    if(await page.locator('#range').getAttribute('max')!==String(n-1))throw Error('counts '+f);
    await page.click('#next');await page.click('#prev');
    if(await page.evaluate(()=>document.body.scrollWidth>innerWidth||document.querySelectorAll('tr.pick').length!==1||/NaN|undefined/.test(document.body.innerText)))throw Error(width+' '+f);
  }
  if(errors.length)throw Error(errors.join());console.log(width,'OK');await page.close();
 }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
