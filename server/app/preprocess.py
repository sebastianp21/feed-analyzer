"""Text cleanup shared by training (model/prepare_data.py) and the server.

Our datasets mark usernames and links in different ways:
  TweetTopic: {{USERNAME}}, {{URL}}, {@WA Police Force@}
  TweetEval:  @user, URL
  Webis / X:  real @handles and https://... links
How often posts contain mentions and links depends on the dataset, not the
category, so leaving them in lets the model learn "has a mention -> news/other"
instead of learning the wording. So every source, and every live post, goes
through normalize_text():
  - mentions and links are removed
  - TweetTopic's named entities ({@WA Police Force@}) become plain names,
    since on X they are ordinary words, not mentions
"""

import html
import re

TWEETTOPIC_ENTITY = re.compile(r"\{@([^{}]*)@\}")  # {@Some Name@}
URL = re.compile(r"(https?://|www\.)\S+")
MENTION = re.compile(r"(?<!\w)@\w+")  # not the @ inside an email address
WHITESPACE = re.compile(r"\s+")


def normalize_text(text):
    text = html.unescape(text)  # "&amp;" -> "&" (common in tweet dumps)
    text = text.replace("{{USERNAME}}", " ").replace("{{URL}}", " ")
    text = TWEETTOPIC_ENTITY.sub(r"\1", text)
    text = URL.sub(" ", text)
    text = MENTION.sub(" ", text)
    text = re.sub(r"\bURL\b", " ", text)  # TweetEval's link placeholder
    return WHITESPACE.sub(" ", text).strip()
