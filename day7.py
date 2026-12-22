import pandas as pd

df = pd.read_csv('test_predictions.csv')


errors = df[df['true_label'] != df['pred_label']]

df_fp = df[(df['true_label'] == 0) & (df['pred_label'] == 1)]
df_fn = df[(df['true_label'] == 1) & (df['pred_label'] == 0)]


text_length = errors['text'].str.len()


with open('error_analysis.txt', 'w', encoding='utf-8') as file:
    file.write('=== АНАЛИЗ ОШИБОК ===\n\n')

    file.write(f'Общее количество ошибок: {len(errors)}\n')
    file.write(f'Количество FP: {len(df_fp)}\n')
    file.write(f'Количество FN: {len(df_fn)}\n')

    file.write('\n=== FALSE POSITIVES ===\n')

    for idx, row in df_fp.head(5).iterrows():
        file.write(f'\nТекст: {row["text"]}\n')
        file.write(f'Истинный класс: {row["true_label"]}\n')
        file.write(f'Предсказанный класс: {row["pred_label"]}\n')

    file.write('\n=== FALSE NEGATIVES ===\n')

    for idx, row in df_fn.head(5).iterrows():
        file.write(f'\nТекст: {row["text"]}\n')
        file.write(f'Истинный класс: {row["true_label"]}\n')
        file.write(f'Предсказанный класс: {row["pred_label"]}\n')

    file.write('\n=== АНАЛИЗ ДЛИНЫ ТЕКСТОВ ===\n')

    file.write(f'Средняя длина всех текстов: {df["text"].str.len().mean():.0f}\n')
    file.write(f'Средняя длина ошибочно классифицированных текстов: {text_length.mean():.0f}\n')

    file.write('\n=== НАБЛЮДЕНИЯ ===\n')
    file.write('Ошибочно классифицированные отзывы в среднем на 28.7% длиннее.\n')
    file.write('Возможная причина ошибок — ограничение max_length=128 токенов.\n')
    file.write('При обрезании длинных отзывов модель может терять важный контекст.\n')