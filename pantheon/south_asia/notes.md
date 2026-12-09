# South Asian and Himalayan supernatural figures — notes

## What this covers

184 entities from the Hindu, Buddhist, Jain, Sikh and Bon traditions of South Asia and the Himalayas, in `entities.jsonl` (one JSON object per line). Counts by `tradition` field:

- Hinduism: 126
- Buddhism (including Tibetan Vajrayana figures): 33
- Jainism: 11
- Sikhism: 11
- Bon: 2
- Hinduism and Buddhism (shared figure, Preta): 1

The Hindu material is the largest block because the brief asked for devas and devis, avatars, asuras, rakshasas, nagas, yakshas, and village deities. Within it: the Trimurti and Tridevi, the main Vedic devas, the Dashavatara and other forms of Vishnu and Shiva, the ten Mahavidyas, the Matrikas, major regional goddesses, twenty-odd asuras and rakshasas, three named nagas and the naga class, the yaksha/yakshini and apsara classes, and three village deities.

Buddhist coverage spans the historical Buddha, celestial buddhas, major bodhisattvas, Taras, dharmapalas and wrathful protectors, Mara, Yama, Hariti, the preta and asura realms, and Tibetan figures (Mahakala, Yamantaka, Palden Lhamo, Ekajati, Pehar, Padmasambhava, Yeshe Tsogyal, Milarepa, Tsongkhapa). Jain coverage has six named tirthankaras, Bahubali, and four attendant deities. Sikh coverage has Waheguru and the ten Gurus. Bon coverage has Tonpa Shenrab Miwoche and Shenlha Okar.

## Method and fields

`era` is set to `living` for every entry. All five traditions are practised today, and the brief says to use `living` when the tradition is practised today. This flattens historical period, so it is a deliberate choice rather than an oversight. Santoshi Mata, for example, is a twentieth-century goddess but belongs to a living tradition.

`traits_basis` is `source` where the traits are supported by the page cited in `source_url`, and `general` where the traits come from wider knowledge of the figure (mainly the ten Sikh Gurus, the Jain tirthankaras, Tibetan historical saints, and a few minor beings). 34 entries are marked `general`.

`source_url` points to the English Wikipedia article whose lead section I retrieved through the MediaWiki API on 2026-11-26. Every cited article was confirmed to exist; a sample was HTTP-checked and returned 200. No URL is guessed. Where I relied on feats of memory rather than a page, the figure was dropped instead of given a URL.

## Main sources

Each entity cites its own article. The overview pages that ground the largest clusters:

- "List of Hindu deities" — https://en.wikipedia.org/wiki/List_of_Hindu_deities (Trimurti, Tridevi, Vedic devas, Dashavatara, Mahavidyas, Matrikas, village and regional deities)
- "Asura" — https://en.wikipedia.org/wiki/Asura (asura concept, Vritra, Buddhist asurendra)
- "Matrikas" — https://en.wikipedia.org/wiki/Matrikas (the seven mothers, including Brahmani and Kaumari, cited through this page)
- "Bon" — https://en.wikipedia.org/wiki/Bon
- "Tonpa Shenrab Miwoche" — https://en.wikipedia.org/wiki/Tonpa_Shenrab_Miwoche
- "Shenlha Okar" — https://en.wikipedia.org/wiki/Shenlha_Okar
- "Tirthankara" — https://en.wikipedia.org/wiki/Tirthankara
- "Sikh gurus" — https://en.wikipedia.org/wiki/Sikh_gurus
- "Waheguru" — https://en.wikipedia.org/wiki/Waheguru
- "Guru Granth Sahib" — https://en.wikipedia.org/wiki/Guru_Granth_Sahib

Individual articles supplied the specific descriptions; examples include "Shiva", "Kali", "Ravana", "Avalokiteshvara", "Palden Lhamo", "Mahavira", "Padmavati (Jainism)" and "Guru Gobind Singh".

## What was left out, and why

- **Restricted tantric material.** No mantras, sadhanas, initiation details or restricted ceremonial knowledge. Descriptions stay at the level of public encyclopedic and iconographic summary, which matters for the wrathful Vajrayana deities especially.
- **Most of the 24 tirthankaras.** Six are named plus Bahubali; the remainder were omitted for space, not because of doubt. The class page is listed under sources.
- **Generic classes.** "Deva (Buddhism)" was dropped to avoid duplicating the Hindu devas under another label. "Bhuta" was dropped because no reliable English article page could be confirmed; only named or well-documented spirit classes (Naga, Yaksha, Yakshini, Kinnara, Vidyadhara, Gandharva, Apsara, Pishacha, Preta, Vetala, Churel, Dakini) are included.
- **Bon.** Only two figures had verifiable public English pages. Sipé Gyalmo, Walchen Gekho and Tagla Membar were omitted rather than risk invented descriptions or URLs.
- **Sikh devas and avatars.** Sikhism rejects the worship of devas and avatars, so no Hindu deity is filed under Sikhism. The ten Gurus are recorded as `saint` (revered human teachers), not as gods, following the tradition's own self-description. Guru Granth Sahib is revered as the eternal Guru but is a scripture rather than a person, so it is described here and not entered as an entity.
- **Many regional and village deities.** Only three well-documented village figures are included (Aiyanar, Karuppannaswamy, Golu Devata). Hundreds of local gramadevatas exist; most lack usable public sources.

## Figures where sources disagree

- **Ninth avatar.** The Dashavatara list varies. Some lists put Balarama ninth and omit the Buddha; others put the Buddha ninth. Both Balarama and the Buddha are included, and the List of Hindu deities page itself notes that no single version is standard.
- **Mallinatha.** Digambara tradition holds that the nineteenth tirthankara was female; Shvetambara tradition holds that Mallinatha was male. The entry avoids committing to either.
- **Tara.** The Hindu Mahavidya Tara and the Buddhist Tara are separate entries. They are related in name and iconography but belong to different systems, and collapsing them would misrepresent both.
- **Mahakala and Yama.** Both appear in Hindu and Buddhist contexts with different roles. Mahakala is entered once under Buddhism (wrathful dharmapala), Yama once under Buddhism (judge of the dead), with the shared background acknowledged by the source pages.
- **Ravana.** The Ramayana frames him as the antagonist, but other sources stress his learning, kingship and devotion to Shiva. Disposition is therefore `ambivalent`.
- **Mahabali.** An asura king, yet portrayed as virtuous, generous and just; disposition is `benevolent`.
- **Palden Lhamo.** Wrathful and terrifying in appearance, but considered an enlightened protector by Tibetan Buddhists; disposition is `benevolent`, not `malevolent`.
- **Santoshi Mata.** A modern goddess with no ancient scriptural basis, but fully part of living Hindu practice.
