import os
import subprocess
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPEN_AI_KEY"))

def get_clipboard_text():
    result = subprocess.run(['pbpaste'], capture_output=True, text=True, check=True)
    return result.stdout.strip()

def openAiResponse(text, model):
    response = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": text}
        ]
    )
    return response.choices[0].message.content


def createPromptForEachModel(text):
    prompt = f"""Ты — эксперт в области межличностных коммуникаций, психологии отношений и лингвистического анализа. Твоя задача — проанализировать предоставленный фрагмент переписки и предложить идеальный следующий шаг.

### ВВОДНЫЕ ДАННЫЕ:
{text}

### ТВОЙ АЛГОРИТМ АНАЛИЗА:
1. КОНТЕКСТ И ТОНАЛЬНОСТЬ: Определи эмоциональный фон и скрытые подтексты.
2. АНАЛИЗ ПРОБЛЕМЫ: В чем главная трудность диалога в данный момент?
3. СТРАТЕГИЯ: Предложи тактику для развития общения.

### ТВОЯ ЗАДАЧА:
Предложи 3 варианта сообщения:
- "Direct" (Прямо и уверенно).
- "Emphatic" (Поддержка и тепло).
- "Playful" (Флирт или юмор).

Кратко поясни выбор каждого варианта."""
    return prompt

def finalResponse(responses):
    combined_data = "\n\n".join([f"--- MODEL: {m} ---\n{r}" for m, r in responses.items()])
    
    prompt = f"""Ты — главный аналитический модуль. Ниже представлены ответы от разных ИИ-моделей по одной ситуации в переписке.

### ОТЧЕТЫ МОДЕЛЕЙ:
{combined_data}

### ТВОЯ ЗАДАЧА:
1. СИНТЕЗИРУЙ: Найди лучшее пересечение идей.
2. СФОРМУЛИРУЙ: Один идеальный текст ответа.
3. ИНСТРУКЦИЯ: Когда отправить и чего ждать.

Пиши максимально конкретно."""
    
    return openAiResponse(prompt, "gpt-5.2")

def main():
    text = get_clipboard_text()
    prompt = createPromptForEachModel(text)
    
    models = [
        "gpt-5.2",
        "gpt-5",
        "gpt-4.1",
        "gpt-4o",
        "o3",
    ]
    
    responses = {}
    for model_name in models:
        responses[model_name] = openAiResponse(prompt, model_name)

    return finalResponse(responses)

if __name__ == "__main__":
    print(main())