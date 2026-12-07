"""Build data/qrels.json with rule-based relevance judgements.

A chunk is relevant to a query if its text satisfies every regex of the query's rule
and its header ("Page – Section") matches the header regex.  Rules are written from the
information need, NOT from any ranker's output, so they don't favour a method.
Run from project root:  python -m ranking.make_qrels   (then spot-check with --show)
"""
import json, re, sys

# query -> (header regex, all-of body regexes)
RULES = {
 # query: (header regex on "Page – Section" or None, [body regexes that must all match])
 # transport
 "how to get from Phnom Penh to Siem Reap by bus": (r"By bus|By road|Siem Reap to Phnom Penh|Phnom Penh to Siem Reap|Siem Reap – Get in$|Phnom Penh – Get in$", [r"Phnom Penh", r"Siem Reap", r"\b(bus|buses|coach(es)?)\b"]),
 "boat trip between Siem Reap and Battambang": (r"Get in|Get around", [r"\b(boat|ferry|ferries)\b", r"Battambang", r"Siem Reap"]),
 "taxi from Phnom Penh to Kampot": (r"^(Kampot|Cambodia) – Get (in|around)", [r"\b(taxi|taxis)\b", r"Phnom Penh"]),
 "train from Phnom Penh to Sihanoukville": (r"Get (in|around)", [r"\btrains?\b|railway", r"Sihanoukville|Phnom Penh"]),
 "crossing the Thai border at Poipet": (r"^Poipet|By road|By bus|Bangkok to Siem Reap", [r"border|cross", r"Poipet|Aranyaprathet"]),
 "ferry to Koh Rong island": (r"^Koh Rong – Get in|^Sihanoukville – Get|^Cambodia – Get", [r"ferry|ferries|speedboat", r"Koh Rong"]),
 # attractions
 "visiting Angkor Wat at sunrise": (r"^Angkor|^Siem Reap", [r"Angkor Wat", r"sunrise|sun-rise|dawn"]),
 "temples to see at Koh Ker": (r"^Koh Ker – (See|Overview)", [r"temple|prasat|pyramid"]),
 "Bokor National Park hill station sights": (r"^Bokor National Park – (See|Overview)", [r"."]),
 "Tonle Sap floating villages": (r"", [r"floating (village|house|community)", r"Tonle Sap|Chong Khneas|Kampong Phluk|Kompong Phluk"]),
 "wildlife and Irrawaddy dolphins in Kratie": (r"^Kratie", [r"dolphin"]),
 # costs / accommodation
 "cheap budget guesthouses in Kampot": (r"^Kampot – Sleep( – Budget)?$", [r"."]),
 "how much does a hotel cost in Siem Reap": (r"^Siem Reap – Sleep", [r"US\$|\$\s?\d"]),
 "ATM and exchanging money in Cambodia": (r"– Buy – Money|– Connect|^Cambodia – Buy", [r"\bATMs?\b|exchange|riel|US dollars"]),
 "Angkor pass ticket price": (r"^Angkor Archaeological Park – (Fees|Get in)", [r"pass|ticket", r"US\$"]),
 # tips
 "scams and safety tips for tourists": (r"– Stay safe", [r"scam|theft|thieves|robber|snatch|pickpocket|bag"]),
 "visa requirements and e-visa for Cambodia": (r"^Cambodia – Get in – Entry", [r"visa"]),
 "vaccinations and health risks such as dengue and malaria": (r"– Stay healthy", [r"dengue|malaria|vaccin|hepatitis|rabies"]),
 "traditional Khmer food like amok": (r"– Eat|Cambodian cuisine – Dishes", [r"amok|lok lak|kuy teav|nom banh chok|fish curry|bai sach chrouk"]),
 # vocabulary-mismatch / synonym queries (for the failure analysis)
 "motorbike rental": (r"– Get around", [r"\bmoto(s|bike|rbikes?)?\b|scooter|motorcycle|dirt ?bike", r"rent|hire"]),
 "cheap places to sleep": (r"– Sleep – Budget$|^[^–]+ – Sleep$", [r"guesthouse|hostel|dorm|budget|cheap"]),
 "automobile transport between cities": (r"By (private )?taxi|By car|Other transportation|By road", [r"\bcars?\b|minivan|\bvan\b|taxi", r"private|shared|hire|charter"]),
}

def build(corpus):
    q = {}
    for query, (head, pats) in RULES.items():
        rel = [d for d, c in corpus.items()
               if re.search(head, c["text"].split(". ")[0], re.I)
               and all(re.search(p, c["text"], re.I) for p in pats)]
        q[query] = sorted(rel)
    return q

if __name__ == "__main__":
    corpus = json.load(open("data/corpus.json", encoding="utf-8"))
    qrels = build(corpus)
    if "--show" in sys.argv:
        sys.stdout.reconfigure(encoding="utf-8")
        for k, v in qrels.items():
            print(f"\n## {k}  ({len(v)})")
            for d in v[:int(sys.argv[-1]) if sys.argv[-1].isdigit() else 3]:
                print("  -", d, "|", corpus[d]["text"][:200].replace("\n", " "))
    else:
        json.dump(qrels, open("data/qrels.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print({k: len(v) for k, v in qrels.items()})
