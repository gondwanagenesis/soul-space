# Modern, syncretic and esoteric supernatural persons

## What this catalogue covers

144 entities, one JSON object per line in `entities.jsonl`. Each row has the eleven requested keys, a live `source_url`, and traits marked `source` or `general`. Every figure is described as the tradition or the cited overview presents it; no ceremonial or secret material is included.

Coverage by current:
- Thelema: 11 (Nuit, Hadit, Ra-Hoor-Khuit, Heru-ra-ha, Hoor-paar-kraat, Babalon, Therion, Aiwass, Choronzon, Maat, Chaos).
- Wicca and neopaganism: 28 (the Wiccan Goddess and Horned God, Triple Goddess, and Celtic, Norse and Egyptian figures as adopted by living pagan traditions).
- Kabbalah and Hermetic Qabalah: 22 (Ein Sof, the ten sephirot, Da'at, and ten qliphoth including Samael).
- Demons, fallen angels and archangels: 15.
- Hermeticism: 4. Theosophy: 5. Channelled New Age: 6.
- Discordianism and chaos-adjacent figures: 4. Rastafari: 3.
- Cao Dai: 6. Japanese new religions: 8 (Tenrikyo, Konkokyo, Oomoto, Mahikari, Nichiren Buddhism).
- Satanism: 1 (Set, as the Temple of Set frames him). Folk saints: 8. Umbanda and Yoruba-derived spirits: 10. Lovecraft's mythos: 13.

## What was left out, and why

- The 72 Goetia spirits belong to the medieval grimoire corpus, not to this modern and syncretic group. The instruction to reach 72 "where it applies" therefore does not apply here. Only Goetic-adjacent figures with a distinct modern occult life (Baphomet, Choronzon) appear.
- Named Enochian angels such as Carmara and Nalvage were omitted: no stable, checkable article describes them, and the Enochian material is largely ceremonial.
- Named chaos-magic servitors and egregores were omitted because published names are personal, variable or not documented in reliable public sources.
- Sanat Kumara, Fohat, Master Hilarion, Lady Nada, Serapis Bey and Paul the Venetian were dropped after checking the available pages: the pages did not describe them well enough to support the fields.
- Nanã and a few minor Umbanda and Tenrikyo figures were dropped for lack of a page that describes them directly. Preto Velho and Caboclo are included using the Umbanda overview, which names and describes them.
- Sananda is included because the encyclopaedia redirects that New Age name to its article on the Theosophical Master Jesus.

## Main sources

All sources are public encyclopaedia articles opened during research. Rows may cite a group overview where that page describes the figure.

- Thelema: https://en.wikipedia.org/wiki/Thelema ; https://en.wikipedia.org/wiki/Nuit ; https://en.wikipedia.org/wiki/Hadit ; https://en.wikipedia.org/wiki/Babalon ; https://en.wikipedia.org/wiki/Aiwass ; https://en.wikipedia.org/wiki/Choronzon
- Wicca and neopaganism: https://en.wikipedia.org/wiki/Wicca ; https://en.wikipedia.org/wiki/Horned_God ; https://en.wikipedia.org/wiki/Triple_Goddess_(Neopaganism) ; https://en.wikipedia.org/wiki/Cernunnos
- Kabbalah: https://en.wikipedia.org/wiki/Sefirot ; https://en.wikipedia.org/wiki/Qliphoth ; https://en.wikipedia.org/wiki/Ein_Sof ; https://en.wikipedia.org/wiki/Samael ; https://en.wikipedia.org/wiki/Lilith
- Enochian and Hermetic: https://en.wikipedia.org/wiki/Enochian_magic ; https://en.wikipedia.org/wiki/Hermes_Trismegistus ; https://en.wikipedia.org/wiki/Poimandres
- Theosophy and channelling: https://en.wikipedia.org/wiki/Theosophy ; https://en.wikipedia.org/wiki/Ascended_master ; https://en.wikipedia.org/wiki/Koot_Hoomi ; https://en.wikipedia.org/wiki/Morya_(Theosophy) ; https://en.wikipedia.org/wiki/Seth_Material ; https://en.wikipedia.org/wiki/Ramtha ; https://en.wikipedia.org/wiki/Kryon
- Discordianism: https://en.wikipedia.org/wiki/Discordianism ; https://en.wikipedia.org/wiki/Eris_(mythology)
- Rastafari: https://en.wikipedia.org/wiki/Rastafari ; https://en.wikipedia.org/wiki/Jah ; https://en.wikipedia.org/wiki/Haile_Selassie
- Cao Dai: https://en.wikipedia.org/wiki/Caodaism ; https://en.wikipedia.org/wiki/Nguy%E1%BB%85n_B%E1%BB%89nh_Khi%C3%AAm
- Japanese new religions: https://en.wikipedia.org/wiki/Tenrikyo ; https://en.wikipedia.org/wiki/God_in_Tenrikyo ; https://en.wikipedia.org/wiki/Konkokyo ; https://en.wikipedia.org/wiki/Konjin ; https://en.wikipedia.org/wiki/Mahikari_movement
- Satanism: https://en.wikipedia.org/wiki/Satanism ; https://en.wikipedia.org/wiki/Satan ; https://en.wikipedia.org/wiki/Set_(deity)
- Folk saints: https://en.wikipedia.org/wiki/Santa_Muerte ; https://en.wikipedia.org/wiki/Maxim%C3%B3n ; https://en.wikipedia.org/wiki/San_La_Muerte
- Spiritism and Umbanda: https://en.wikipedia.org/wiki/Kardecist_spiritism ; https://en.wikipedia.org/wiki/Umbanda ; https://en.wikipedia.org/wiki/Eshu
- Lovecraft: https://en.wikipedia.org/wiki/List_of_Cthulhu_Mythos_deities ; https://en.wikipedia.org/wiki/Cthulhu

## Figures where sources disagree or labels are unstable

- **Samael** is an archangel in some Jewish sources and a qliphothic adversary in Hermetic Qabalah. The row uses kind `angel` with disposition `ambivalent`.
- **Lilith** is a demon, a night spirit, a kabbalistic figure and, in modern neopaganism, an independent goddess. The row uses `demon` and disposition `varies`.
- **Satan** and **Lucifer** carry incompatible readings: accuser or tempter in Abrahamic texts, symbolic principle in LaVeyan Satanism, and a positive or adversarial figure in theistic Satanism. Both rows use `varies`.
- **Baphomet** is simultaneously a symbol, a deity and a polemical accusation; the row treats it as a deity in Western esotericism with `ambivalent` disposition.
- **Chaos** in Thelema is a creedal deity-like principle, not a narrative character.
- **Haile Selassie I** is regarded by many Rastafari as divine and by others as a revered king and prophet. The row uses kind `other`, not `supreme being`.
- **Maximón** and **San La Muerte** are loved and feared; sources routinely call them ambivalent.
- **The Wiccan Goddess and Horned God** are treated by many practitioners as one duotheistic pair rather than as separate persons; they are split here for the schema.
- **Sananda** is a New Age name for the Master Jesus, so its encyclopaedia page is the Theosophical one.

## Method notes

Source pages were retrieved through the Wikipedia API on 2026-11-26. Traits marked `general` come from standard scholarly and traditional characterisations rather than a direct quotation from the linked page. No figure, domain or URL was invented. Kind, era and disposition use only the values allowed by the brief.
