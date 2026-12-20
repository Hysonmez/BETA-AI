# Kararlar ve varsayımlar

1. **Ana metrik AbsRel.** Kare başına hesaplanıp kareler üzerinden ortalanır; ölçek hizalaması yapılmaz. Yalnızca
   0,15-6 m arasındaki referans pikselleri sayılır.
2. **Kırpma.** Eğitimdeki gibi ortadan 4:3. Daha geniş görüntülerde kırpma dışında tahmin üretilmez ve o pikseller
   metriğe katılmaz. 640×480 görüntü kırpılmaz.
3. **Gecikme ve FPS** ön işleme + model + son işlemeyi kapsar; dosya okuma ve ilk 5 ısınma çıkarımı hariçtir.
   `model_ort_ms` yalnızca model süresidir.
4. **onnxruntime ve numpy requirements.txt'te yok.** `olcum/calistir.py` sanal ortamı referans ortamın paketlerini
   görecek biçimde kurar; PyPI onnxruntime'ı TI'ın TIDL destekli sürümünü gölgelerdi.
5. **Test setinde hedef derinlik** 16 bit PNG, milimetre. 0, D435i'nin ölçemediği pikseldir.
6. **Harita.** İlk karede kameranın yatay baktığı varsayılır. Zemin, kameranın altındaki en kalabalık voksel
   katmanıdır. Odometri ve harita varsayılan olarak model derinliğini kullanır; `--kamera-derinligi` ile D435i
   derinliğiyle karşılaştırılabilir.
