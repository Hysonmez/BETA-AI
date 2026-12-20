// Sıfır Faz vurucu denetleyicisi (Arduino Uno/Nano veya ESP32)
// Seri porttan 'V' gelince bir kez vurur ve "OK" döner.
//
// SOLENOID modunda: pin 7 -> MOSFET (örn. IRLZ44N) kapısı; solenoid 12 V ayrı kaynaktan,
//   solenoid uçlarına ters diyot (1N4007) ŞART. Toprak kart/Arduino ile ortak.
// SERVO modunda: servo sinyali pin 9; servo 5-6 V ayrı kaynaktan beslenir (Arduino 5V pininden DEĞİL).
//
// Her vuruşun aynı kuvvette olması için darbe süresi / açılar sabit tutulur; değiştirirseniz veri setini yeniden toplayın.

#define SOLENOID 0          // 1: solenoid, 0: servo (mekanik/ tasarımı: SG90 vurucu)

#if !SOLENOID
#include <Servo.h>
Servo servo;
const int SERVO_PIN = 9;
// mekanik/ kafası: kolu servo 90°'deyken yataydan 30° YUKARI bakacak şekilde horn'a takın.
// Vuruş komutu yataydan 25,2° aşağı = 55,2° dönüş: rijit kol bilyeyi panele 2,5 mm kala durdurur, yaprak yay vurdurur.
// Servo ters yönde dönüyorsa ACI_VUR = 35 yapın.
const int ACI_HAZIR = 90;   // dinlenme (bilye panelden 34 mm yukarıda)
const int ACI_VUR = 145;    // vuruş komutu
#endif

const int SOLENOID_PIN = 7;
const int DARBE_MS = 15;    // solenoid enerjili kalma süresi

void setup() {
  Serial.begin(115200);
#if SOLENOID
  pinMode(SOLENOID_PIN, OUTPUT);
  digitalWrite(SOLENOID_PIN, LOW);
#else
  servo.attach(SERVO_PIN);
  servo.write(ACI_HAZIR);
#endif
}

void vur() {
#if SOLENOID
  digitalWrite(SOLENOID_PIN, HIGH);
  delay(DARBE_MS);
  digitalWrite(SOLENOID_PIN, LOW);
  delay(150);               // panel titreşimi sürerken uç geri çekilmiş olsun
#else
  servo.write(ACI_VUR);
  delay(120);
  servo.write(ACI_HAZIR);   // uç panelde kalırsa sesi boğar
  delay(250);
#endif
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 'V') {
      vur();
      Serial.println("OK");
    }
  }
}
