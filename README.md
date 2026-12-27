# Concrete Crack Detector (YOLO26n + FastAPI)

Веб-приложение для автоматического детектирования трещин в бетонных конструкциях и оценки их габаритных размеров (в пикселях и сантиметрах) на базе модели **YOLO26n**.

## Возможности
- Загрузка изображений бетонной поверхности через веб-интерфейс.
- Настройка порога уверенности (`conf`) и масштаба (`px_per_cm`) для перевода размеров в сантиметры.
- Автоматическая разметка найденных трещин (bounding box) и вывод таблицы с результатами.
- Интерактивная документация REST API (Swagger UI) по адресу `/docs`.

## Стек технологий
- **ML / CV:** Python, Ultralytics (`YOLO26n`), OpenCV, Pillow, NumPy
- **Backend:** FastAPI, Uvicorn
- **Frontend:** HTML, CSS, JavaScript

## Структура проекта
```text
concrete-crack-detector/
├── app/
│   ├── main.py              # FastAPI-сервер и эндпоинт /predict
│   └── static/
│       └── index.html       # Веб-интерфейс
├── models/
│   └── best.pt              # Обученные веса YOLO26n
├── scripts/
│   ├── train.py             # Скрипт обучения модели (Colab)
│   └── eval_mae.py          # Скрипт расчёта mAP50 и MAE
├── requirements.txt         # Зависимости Python
├── .gitignore
└── README.md
