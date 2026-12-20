--  Drone tespiti çekirdeğinin SPARK (biçimsel olarak doğrulanmış Ada) sürümü.
--
--  Rust çekirdeğindeki (rust/cekirdek) en sık çalışan ve en kritik parçalar burada yeniden yazılıp
--  GNATprove ile KANITLANIR: hiçbir girdi için çalışma anı hatası (taşma, sıfıra bölme, dizi sınırı
--  aşımı, aralık dışı değer) olmadığı ve işlevsel sözleşmelerin (ör. NMS'nin eleme kuralı) her zaman
--  sağlandığı. Sonuçlar Rust sürümüyle sınama verisinde birebir karşılaştırılır (sinama/).
--
--  Doğrulama:  cd spark && alr exec -- gnatprove -P drone_spark.gpr --level=2

package Drone_Spark with SPARK_Mode, Pure is
end Drone_Spark;
