"""Engelsiz Rota veri setini FiftyOne uygulamasında açar. Tarayıcı sekmesi kapatılınca kapanır."""
import fiftyone as fo

ds = fo.load_dataset("zemin_gozu")
print(f"Engelsiz Rota veri seti açılıyor: {len(ds)} örnek")
print("Tarayıcı açılmazsa şu adrese gidin: http://localhost:5151")
print("Kapatmak için tarayıcı sekmesini kapatın ya da bu pencereyi kapatın.")
session = fo.launch_app(ds, port=5151)
session.wait()
