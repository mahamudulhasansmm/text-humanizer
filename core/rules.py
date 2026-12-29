"""Hand-written phrase knowledge.

Pattern markup:   {v:use}  any form of the verb "use"
                  {a:vital} the word "vital" used as an adjective
In a replacement, {v:...} is put into the same form as the matched verb.

Each rule: (pattern, replacement(s), weight, flags)
  weight  how strongly the phrase marks formulaic writing
  flags   start    only at the start of a sentence
          plural   only before a plural noun
          present  only when the matched verb is present tense
          casual   only in the casual tone
          -academic  not in the academic tone
"""

RULES = [
    # Empty lead-ins
    ("it is important to note that", "", 4, "start"),
    ("it is worth noting that", "", 4, "start"),
    ("it is worth mentioning that", "", 4, "start"),
    ("it should be noted that", "", 4, "start"),
    ("it is crucial to understand that", "", 4, "start"),
    ("needless to say ,", "", 3, "start"),
    ("however , it is important to note that", "However,", 4, "start"),
    ("however , it is worth noting that", "However,", 4, "start"),
    # Additive transitions carry little meaning; contrast words are kept.
    ("moreover ,", ["", "Also,"], 3, "start"),
    ("furthermore ,", ["", "Also,"], 3, "start"),
    ("additionally ,", ["", "Also,"], 3, "start"),
    ("in addition ,", ["", "Also,"], 2, "start"),
    ("nevertheless ,", "Still,", 2, "start"),
    ("nonetheless ,", "Even so,", 2, "start"),
    ("consequently ,", "As a result,", 2, "start"),
    ("in conclusion ,", "Overall,", 3, "start"),
    ("in summary ,", "Overall,", 2, "start"),
    ("to summarize ,", "In short,", 2, "start"),
    ("in today's fast-paced world ,", "Today,", 4, "start"),
    ("in today's digital age ,", "Today,", 4, "start"),
    ("in today's digital world ,", "Today,", 4, "start"),
    ("in today's rapidly evolving world ,", "Today,", 4, "start"),
    ("in today's modern world ,", "Today,", 4, "start"),
    ("in the modern era ,", "Today,", 3, "start"),
    # Wordy connectors
    ("in order to", "to", 2, ""),
    ("due to the fact that", "because", 3, ""),
    ("despite the fact that", "although", 3, ""),
    ("in the event that", "if", 3, ""),
    ("for the purpose of", "for", 2, ""),
    ("with regard to", "about", 2, ""),
    ("with respect to", "regarding", 1, "-academic"),
    ("in the realm of", "in", 3, ""),
    ("in the field of", "in", 1, ""),
    ("prior to", "before", 1, ""),
    ("at this point in time", "now", 3, ""),
    ("on a daily basis", ["every day", "daily"], 2, ""),
    ("on a regular basis", "regularly", 2, ""),
    ("in a timely manner", "on time", 2, ""),
    ("when it comes to", "for", 2, "start"),
    # Quantity phrases
    ("a wide range of", ["many", "many different"], 3, "plural"),
    ("a wide array of", ["many", "many different"], 3, "plural"),
    ("a wide variety of", ["many", "many different"], 3, "plural"),
    ("a plethora of", ["many", "plenty of"], 4, "plural"),
    ("a myriad of", ["many", "plenty of"], 4, "plural"),
    ("a multitude of", ["many", "plenty of"], 3, "plural"),
    ("numerous", "many", 1, "plural"),
    ("the vast majority of", "most", 2, "plural"),
    # Stock verb phrases
    ("{v:play} a crucial role in", ["{v:contribute} greatly to", "{v:have} a major part in"], 4, ""),
    ("{v:play} a vital role in", ["{v:contribute} greatly to", "{v:have} a major part in"], 4, ""),
    ("{v:play} a pivotal role in", ["{v:contribute} greatly to", "{v:have} a major part in"], 4, ""),
    ("{v:play} a significant role in", ["{v:contribute} greatly to", "{v:have} a major part in"], 4, ""),
    ("{v:play} a key role in", ["{v:contribute} greatly to", "{v:have} a major part in"], 3, ""),
    ("{v:play} an important role in", ["{v:contribute} greatly to", "{v:have} a major part in"], 3, ""),
    ("{v:be} a testament to", "{v:show}", 4, ""),
    ("{v:stand} as a testament to", "{v:show}", 4, ""),
    ("{v:serve} as a testament to", "{v:show}", 4, ""),
    ("{v:shed} light on", "{v:explain}", 3, ""),
    ("{v:pave} the way for", "{v:make} room for", 3, ""),
    ("{v:have} the potential to", "could", 2, "present"),
    ("{v:be} able to", "can", 1, "present"),
    ("{v:navigate} the complexities of", "{v:handle} the challenges of", 4, ""),
    ("{v:gain} a deeper understanding of", "{v:understand} more about", 3, ""),
    ("{v:make} a decision", "{v:decide}", 1, ""),
    ("{v:conduct} an analysis of", "{v:analyze}", 2, ""),
    ("{v:have} a significant impact on", "{v:have} a major effect on", 2, ""),
    ("{v:have} a profound impact on", "{v:have} a deep effect on", 3, ""),
    # Overused single words
    ("{v:delve} into", ["{v:examine}", "{v:look} into"], 4, ""),
    ("{v:utilize}", "{v:use}", 3, ""),
    ("{v:utilise}", "{v:use}", 3, ""),
    ("{v:leverage}", "{v:use}", 3, ""),
    ("{v:harness}", "{v:use}", 3, ""),
    ("{v:facilitate}", "{v:support}", 2, ""),
    ("{v:foster}", ["{v:build}", "{v:encourage}"], 3, ""),
    ("{v:underscore}", "{v:show}", 3, ""),
    ("{v:showcase}", "{v:show}", 3, ""),
    ("{v:bolster}", "{v:strengthen}", 3, ""),
    ("{v:enhance}", ["{v:improve}", "{v:strengthen}"], 2, ""),
    ("{v:revolutionize}", "{v:reshape}", 3, ""),
    ("{v:empower}", "{v:help}", 3, ""),
    ("{v:commence}", "{v:begin}", 2, ""),
    ("{v:necessitate}", "{v:require}", 2, ""),
    ("{v:streamline}", "{v:simplify}", 2, ""),
    ("utilization", "use", 2, ""),
    ("individuals", "people", 1, ""),
    ("{a:crucial}", ["important", "essential"], 2, ""),
    ("{a:pivotal}", ["important", "central"], 3, ""),
    ("{a:vital}", ["essential", "important"], 1, ""),
    ("{a:intricate}", "complex", 2, ""),
    ("{a:multifaceted}", "complex", 3, ""),
    ("{a:robust}", ["strong", "reliable"], 2, "-academic"),
    ("{a:seamless}", "smooth", 3, ""),
    ("seamlessly", "smoothly", 3, ""),
    ("{a:comprehensive}", "wide-ranging", 2, ""),
    ("cutting-edge", ["advanced", "modern"], 3, ""),
    ("ever-evolving", "changing", 3, ""),
    ("ever-changing", "changing", 2, ""),
    ("rapidly evolving", "fast-changing", 2, ""),
    ("subsequently", "later", 1, "-academic"),
    ("approximately", "about", 1, "-academic"),
]

# Used only when a word is repeated too often close together.
SYNONYMS = {
    ("improve", "VERB"): ["strengthen", "raise"],
    ("show", "VERB"): ["reveal", "demonstrate"],
    ("help", "VERB"): ["assist", "support"],
    ("provide", "VERB"): ["offer", "give"],
    ("create", "VERB"): ["produce", "build"],
    ("ensure", "VERB"): ["guarantee"],
    ("reduce", "VERB"): ["lower", "cut"],
    ("increase", "VERB"): ["raise"],
    ("require", "VERB"): ["need"],
    ("allow", "VERB"): ["let", "permit"],
    ("enable", "VERB"): ["allow"],
    ("important", "ADJ"): ["essential", "valuable"],
    ("significant", "ADJ"): ["major", "considerable"],
    ("complex", "ADJ"): ["complicated"],
    ("difficult", "ADJ"): ["hard", "challenging"],
    ("different", "ADJ"): ["varied"],
    ("quickly", "ADV"): ["rapidly", "fast"],
    ("significantly", "ADV"): ["considerably", "greatly"],
    ("effectively", "ADV"): ["well"],
}
# "let" and "help" take a bare verb, "permit"/"allow" take "to", so frame matters.
NEEDS_NO_TO = {"let", "assist", "support", "raise", "cut"}

CONTRACTIONS = {
    ("do", "not"): "don't", ("does", "not"): "doesn't", ("did", "not"): "didn't",
    ("is", "not"): "isn't", ("are", "not"): "aren't", ("was", "not"): "wasn't",
    ("were", "not"): "weren't", ("has", "not"): "hasn't", ("have", "not"): "haven't",
    ("would", "not"): "wouldn't", ("should", "not"): "shouldn't",
    ("could", "not"): "couldn't", ("will", "not"): "won't", ("can", "not"): "can't",
    ("it", "is"): "it's", ("that", "is"): "that's", ("they", "are"): "they're",
    ("we", "are"): "we're", ("you", "are"): "you're", ("i", "am"): "I'm",
}

# Trailing ", allowing ..." clauses that can stand alone as "This allows ..."
RESULT_VERBS = {
    "allow", "enable", "make", "help", "lead", "ensure", "reduce", "improve",
    "create", "give", "provide", "cause", "result", "let", "save", "increase",
    "encourage", "support", "strengthen", "show", "lower",
}
