import {comparison,stats} from './track.js'
import {decimal,mmss} from './charts.js'

const reasons={
  better_later:'Model daha sakin bir aralık öngörüyor. Bir sonraki adımda yeni sensör verisiyle tekrar karar verecek.',
  motion:'Beklenen hareket tek başına 1,50 °/s sınırını aşıyor. Sistem ölçüm önermedi.',
  uncertain:'Beklenen hareket sınır içinde, ancak belirsizlik payı eklenince üst tahmin 1,50 °/s sınırını aşıyor.',
  within_budget:'Belirsizlik payı eklendiğinde bile üst tahmin 1,50 °/s sınırını aşmıyor.'
}
export function explanation(track,t){
  const {e,i,j}=track.at(t);
  if(!e||e[0]==='x')return '<p>İlk karar için iki saniyelik kesintisiz hareket verisi gerekir. Bu ekran karar anındaki tahmini ve hedef tamamlandığında sonucu gösterir.</p>';
  const [type,slot,expected,upper,forecast,cause]=e;
  const pair=comparison(track,j,i);
  const [less,same,more]=stats(track,i);
  const max=Math.max(1.5,...forecast);
  const bars=forecast.map((v,k)=>'<div class="candidate"><b>'+decimal(v)+'</b><i style="height:'+Math.max(2,55*v/max)+'px"></i><small>'+(slot+k)*100+'</small></div>').join('');
  const result=pair?'<div class="compare"><div>İlk fırsatta<b>'+decimal(pair.first,3)+' °/s</b></div><div>Seçilen anda<b>'+decimal(pair.chosen,3)+' °/s</b></div></div>':'';
  const diff=pair?pair.chosen-pair.first:0;
  const comment=pair?(diff===0?slot===0?'İlk fırsat seçildi.':'İki anda da hareket eşit.':'Seçilen anda hareket '+decimal(Math.abs(diff),3)+' °/s daha '+(diff>0?'yüksek.':'düşük.')):type==='w'?'İstek henüz sonuçlanmadı.':'Karşılaştırma için iki hedefin de tamamlanmış olması gerekiyor.';
  return '<div class="stamp">'+track.name+' · '+mmss(track.rows[j][0])+' · Karar anı</div>'+
    '<p>'+(reasons[cause]||'Üst tahmin hareket sınırıyla karşılaştırılır.')+'</p>'+
    '<div class="math">'+decimal(expected,3)+' + '+decimal(upper-expected,3)+' = <b>'+decimal(upper,3)+' °/s</b></div><div class="stamp">Tahmin + belirsizlik payı = üst tahmin</div>'+
    '<p><strong>Kalan adaylar</strong> · Açısal hız tahmini (°/s)</p><div class="bars">'+bars+'</div>'+
    '<div class="stamp">Ek bekleme (ms) · İlk sütun şu anki aday</div>'+
    '<p><strong>Gerçekte ne oldu?</strong></p>'+result+'<p>'+comment+'</p>'+
    '<div class="summary">Tamamlanan '+(less+same+more)+' karşılaştırma · Temkinli kararlar dahil<br><b>'+less+' daha düşük</b> · '+same+' eşit · <em>'+more+' daha yüksek</em></div>'+
    '<p class="stamp">Aynı isteğin ilk ve seçilen 100 ms aralıkları karşılaştırılır. Hareketin azalması tek başına ölçüm hatasının azaldığını kanıtlamaz.</p>';
}
