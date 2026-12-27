1. *Запуск train.py*

python train.py leaves.zip --out run --seed 42 --jobs 6

 - leaves.zip	Исходный набор фотографий
 - --out run	Папка для результатов
 - --seed 42	Фиксированное случайное зерно
 - --jobs 6	Количество рабочих процессов

2. *Запуск predict.py*

python predict.py run/demo/leaf.jpg --model run/model.zip --out demo.png

 - run/demo/leaf.jpg — фотография для распознавания
 - --model run/model.zip — архив обученной модели
 - --out prediction.png — имя файла с визуальным результатом

3. *Запуск Distribution.py*

python Distribution.py leaves.zip --out charts --no-show

 - leaves.zip — архив с исходными изображениями
 - --out charts — папка для сохранения результатов
 - --no-show — не открывать окна с графиками

4. *Запуск Augmentation.py*

python Augmentation.py run/demo/leaf.jpg --out variants --seed 42 --no-show

 - run/demo/leaf.jpg — фотография, которую нужно преобразовать
 - --out variants — папка для сохранения результатов
 - --seed 42 — фиксированное значение генератора случайных чисел
 - --no-show — не открывать графические окна


4. *Запуск Transformation.py*

python Transformation.py run/demo/leaf.jpg -dst stages --no-show

 - run/demo/leaf.jpg — исходная фотография
 - -dst stages — папка для сохранения результатов
 - --no-show — не открывать окна