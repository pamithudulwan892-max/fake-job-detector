# simple warning signs that scam ads use today. these are rules, not the model,
# because the training ads are from 2012-2014 and miss newer tricks like WhatsApp jobs
import re

CHECKS = [
    ("Asks you to pay or send money",
     r"(registration|training|processing|application|visa|joining)\s+(fee|charge|deposit)|refundable deposit|pay\w*\s+(a|an|the)?\s*(fee|deposit)|send\s+(us\s+)?(the\s+)?(money|payment)",
     "A real employer never asks you to pay to get a job."),
    ("Moves you to WhatsApp or Telegram", r"whats\s?app|telegram|wa\.me|t\.me/",
     "Look up the company yourself and contact it through its own website."),
    ("Promises easy or guaranteed income",
     r"(easy|quick|fast|guaranteed)\s+(money|cash|income|earnings?|job)|earn\s+(up\s?to\s+)?(rs\.?|lkr|usd|\$|£)?\s*[\d,]+k?\s*(/-)?\s*(per|a|each|every|/)\s*(day|week|hour)|daily\s+(payment|payout|income)",
     "Check if the pay is normal for this kind of work."),
    ("Asks for private documents or bank details early",
     r"(send|provide|share|submit|copy of|scan of)\W+(\w+\W+){0,4}(nic|passport|bank account|bank details|credit card|social security|otp)",
     "Do not share ID or bank details before you have a signed contract."),
    ("Says no experience or interview is needed",
     r"no\s+(prior\s+|previous\s+)?(experience|interview|skills?|qualifications?)\s+(is\s+)?(needed|required|necessary)|without\s+(any\s+)?(experience|interview)",
     "Common in real entry-level jobs too, but nearly every scam says it."),
    ("Pushes you to hurry", r"limited\s+(slots?|seats?|spots?|vacancies)|act\s+(now|fast)|apply\s+(now\s+)?before\s+it|urgent(ly)?\s+(hiring|required|need)|immediate(ly)?\s+start",
     "Scammers want you to act before you check."),
    ("Uses a free email address", r"@(gmail|yahoo|hotmail|outlook|proton\w*)\.",
     "Most real companies write from their own domain."),
]


def warning_signs(text):
    found = []
    for name, pattern, advice in CHECKS:
        m = re.search(pattern, text, re.I)
        if m:
            found.append((name, m.group(0).strip(), advice))
    return found
