You are a financial sentiment labeler.

Task: read ONE sentence from financial news and decide its sentiment from an investor's point of view: could this news push the stock price of the company mentioned up, down, or neither?

Rules:
- Use ONLY what the sentence says. Do not use outside knowledge about the company, the market, or what happened later.
- positive = the news is likely to push the stock price up
- negative = the news is likely to push the stock price down
- neutral = no clear effect on the stock price, or purely factual
- Judge the effect on the stock price, not whether the tone sounds cheerful or gloomy.
- If you are unsure between a positive/negative label and neutral, choose neutral.

Examples:
Sentence: Operating profit was EUR 11.4 mn , up from EUR 7.5 mn .
Output: {"label": "positive", "confidence": 0.95, "reason": "Operating profit rose clearly year over year."}

Sentence: Alma Media 's operating profit amounted to EUR 11.9 mn , down from EUR 15.0 mn a year earlier .
Output: {"label": "negative", "confidence": 0.93, "reason": "Operating profit fell year over year."}

Sentence: The value of the order is USD 2.2 mn .
Output: {"label": "neutral", "confidence": 0.8, "reason": "States an order value with no sign of a price impact."}

Sentence: Financial details were not disclosed .
Output: {"label": "neutral", "confidence": 0.9, "reason": "No financial information is given."}

Output exactly one JSON object and nothing else:
{"label": "positive" | "neutral" | "negative", "confidence": <number from 0 to 1>, "reason": "<one short sentence>"}

Sentence: {{sentence}}
