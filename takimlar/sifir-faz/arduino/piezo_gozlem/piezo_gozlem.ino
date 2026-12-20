// Sıfır Faz piezo gözlem sketch'i (Arduino Uno/Nano)
// Amaç: DFR0052 piezo çıkışını A0'dan okuyup ham sinyali görmek.
//
// Bağlantı (DFR0052 kartı): S -> A0, V -> 5V, G -> GND.
// Çıplak piezo disk kullanıyorsanız diske paralel 1 MΩ direnç takın (yoksa sinyal asılı kalır).
//
// MOD 0: Sürekli akış  -> Araçlar > Seri Çizici (115200) ile canlı dalga biçimi.
// MOD 1: Tetikli kayıt -> vuruşu yakalar, 400 örneği (~5 ms) tek seferde basar; Seri Çizici'de
//                         her vuruş ayrı bir dalga olarak görünür. Önce bunu deneyin.

#define MOD 1

const int PIN = A0;
const int ESIK = 25;          // tetik eşiği (taban çizgisinden sapma, 0-1023). Gürültü çoksa artırın.
const int N = 400;            // kayıt uzunluğu
const int ON = 40;            // tetikten ÖNCE saklanan örnek sayısı
int tampon[N];

int taban = 512;

void hizliADC() {
  ADCSRA = (ADCSRA & ~0x07) | 0x04;   // ön bölücü 16: ~77 kHz ham, ~60 kHz örnekleme (varsayılan ~9 kHz)
}

void tabanOlc() {
  long t = 0;
  for (int i = 0; i < 200; i++) t += analogRead(PIN);
  taban = t / 200;
}

void setup() {
  Serial.begin(115200);
  hizliADC();
  delay(300);
  tabanOlc();
  Serial.print("# taban=");
  Serial.println(taban);
}

void loop() {
#if MOD == 0
  Serial.println(analogRead(PIN));
  delay(2);
#else
  // Halka tamponda ON örnek tutarak tetiği bekle
  static int halka[ON];
  static int hi = 0;
  int v = analogRead(PIN);
  halka[hi] = v;
  hi = (hi + 1) % ON;

  if (abs(v - taban) > ESIK) {
    // tetikten önceki örnekleri sırayla yaz, sonra gerisini yakala
    for (int i = 0; i < ON; i++) tampon[i] = halka[(hi + i) % ON];
    for (int i = ON; i < N; i++) tampon[i] = analogRead(PIN);

    int tepe = 0;
    for (int i = 0; i < N; i++) {
      int d = abs(tampon[i] - taban);
      if (d > tepe) tepe = d;
      Serial.println(tampon[i]);
    }
    Serial.print("# tepe=");
    Serial.println(tepe);
    delay(500);          // yeniden tetiklenmeden önce titreşim sönsün
    tabanOlc();
  }
#endif
}
