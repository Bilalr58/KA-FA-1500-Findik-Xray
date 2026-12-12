# app/

Gradio arayüzü (İP4, Bulut; ısı haritası entegrasyonu: Bilal).

X-ray görüntüsü yüklendiğinde önerilen yöntem (CNN + dondurulmuş DINOv2, yatay/dikey çevirme TTA) ile:

- sağlam / kusurlu kararı ve kusur olasılığı (karar eşiği doğrulama kümesinde seçilen değer),
- CNN ve DINOv2 dallarının ayrı olasılıkları,
- iki dalın Grad-CAM ısı haritaları ve ısı haritası enerjisinin fındık silueti içindeki payı,
- işlem süresi.

```bash
python app/app.py            # GPU varsa GPU ile, http://127.0.0.1:7860
python app/app.py --cpu      # GPU olmadan (görüntü başına ~1,2 s, Grad-CAM dahil)
python app/app.py --seed 123 # başka bir bölmenin modelleriyle
```

`ornekler/` klasöründeki 6 görüntü, 42 numaralı bölmenin test kümesinden alınmıştır (Sportelli vd., 2026, CC BY 4.0); bu görüntüler modellerin eğitiminde kullanılmamıştır.
