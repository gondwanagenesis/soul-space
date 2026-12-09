# European supernatural persons: catalogue notes

## What this covers

`entities.jsonl` holds 211 entries for European traditions, one JSON object per line, with the
eleven requested keys. Every `source_url` is a Wikipedia page I actually requested and confirmed
returned the article (HTTP 200 plus a check that the figure's name occurs on the page).

Breakdown:

| Branch | Entries |
|---|---|
| Norse and Germanic (incl. German, Nordic and Icelandic folklore) | 37 |
| Celtic: Irish, Welsh, Gaulish, plus banshee/leprechaun/púca/selkie | 50 |
| Slavic (gods and household/forest spirits) | 30 |
| Baltic and Old Prussian | 17 |
| Finnish | 16 |
| Sami | 5 |
| Basque | 10 |
| Other European folklore (German, Alpine, general fairy and goblin lore) | 16 |
| Medieval and early-modern demonology (Pseudomonarchia Daemonum, Dictionnaire Infernal) | 30 |

I started from the major pantheon figures (Odin, Thor, Freyja, the Dagda, the Morrígan, Perun,
Veles, Perkūnas, Ukko, Mari, Baba Yaga) and widened to regional and folklore figures.

## Method and conventions

- For each branch I opened the main overview page (list of deities or the tradition page) and
  checked that each planned figure is named on it. Those overview pages are cited directly for the
  handful of figures that have no separate article (Huginn and Muninn, Sleipnir, Dís, Landvættir).
- Every other entry cites the figure's own article. I verified title and page existence for each
  URL rather than constructing them.
- `traits_basis` is `"source"` only for Odin and Kobold, where I read enough of the article text to
  take the adjectives from it. The other 209 entries are `"general"`: the traits are my summary
  from general knowledge of the sources, not lifted from the cited page.
- `era` records when the figure is attested in the tradition's sources, not modern revival:
  pre-Christian gods are `"ancient"`, Mabinogion and saga material `"medieval"`, grimoire and
  folk-belief material `"early-modern"`, and modern Icelandic hidden-people lore `"modern"`.
- No entry is marked `"living"`. This is a deliberate conservative reading: Heathenry, Rodnovery,
  Romuva, and Sámi and Basque revivals are practised today, but the figures themselves belong to
  historical or literary traditions. The supervisor may prefer `"living"` for the whole Norse,
  Slavic, Baltic and Sami sets; the change is mechanical.
- Collective beings (Tuatha Dé Danann, Fomorians) are included because the task names the Tuatha;
  they use `kind: "other"`.
- Descriptions follow the tradition and the cited scholarship. Nothing here comes from initiatory,
  restricted or secret ceremonial material, and no tradition is judged.

## What I left out, and why

- The 72 spirits of the Ars Goetia as a set: the task asks for demonology *beyond* the Goetia, so I
  used Pseudomonarchia Daemonum and Dictionnaire Infernal figures instead. Thirty demonic figures
  are included, twenty-eight of them from those two catalogues plus incubus and succubus; many more
  (Furfur, Gaap, Marchosias, Sabnock, Shax and others) are equally well documented and could be
  added.
- Figures whose article page I could not verify: Sami Sáiva, Njáve, Stállo, Haldi; Basque Mikelats,
  Iratxo, Galtzagorri, Ama Lur, Eguzki; Baltic Mėnulis; Slavic Kostroma, Sirin, Gamayun, Alkonost,
  Drekavac, Psoglav, Ala. They are real figures in the scholarship, but I would not cite a URL I
  had not opened, so they are omitted rather than guessed.
- Heroes, kings and mortals (Cú Chulainn, Fionn mac Cumhaill, Pwyll, Pryderi, Medb) are excluded
  as not supernatural persons. Kullervo is included with `kind: "other"` because the Kalevala
  gives him a mythic, cursed status; this is a judgement call.
- Objects and places (Sampo, Pohjola, Yggdrasil) are outside the brief.
- Minor Norse figures covered only by the list page (Nótt, Dagr, Sól, Máni, Hœnir, Hermóðr, Váli,
  Hjúki and Bil) were cut for balance; they could be added cheaply from the same page.

## Main sources

Overview pages used for coverage checks and for figures without their own article:

- Wikipedia, "List of Germanic deities" — https://en.wikipedia.org/wiki/List_of_Germanic_deities
- Wikipedia, "Norse mythology" — https://en.wikipedia.org/wiki/Norse_mythology
- Wikipedia, "Tuatha Dé Danann" — https://en.wikipedia.org/wiki/Tuatha_D%C3%A9_Danann
- Wikipedia, "Celtic mythology" — https://en.wikipedia.org/wiki/Celtic_mythology
- Wikipedia, "Slavic mythology" — https://en.wikipedia.org/wiki/Slavic_mythology
- Wikipedia, "Baltic mythology" — https://en.wikipedia.org/wiki/Baltic_mythology
- Wikipedia, "Finnish mythology" — https://en.wikipedia.org/wiki/Finnish_mythology
- Wikipedia, "Sámi mythology" — https://en.wikipedia.org/wiki/S%C3%A1mi_mythology
- Wikipedia, "Basque mythology" — https://en.wikipedia.org/wiki/Basque_mythology
- Wikipedia, "Pseudomonarchia Daemonum" — https://en.wikipedia.org/wiki/Pseudomonarchia_Daemonum
- Wikipedia, "Dictionnaire Infernal" — https://en.wikipedia.org/wiki/Dictionnaire_Infernal

Per-figure articles are in the `source_url` field. They are Wikipedia articles, used as a
consistent, checkable baseline; the underlying scholarship named on those pages (Poetic and Prose
Edda, Lebor Gabála Érenn, the Mabinogion, Primary Chronicle, Kalevala, Laxdæla saga, Weyer,
Collin de Plancy) is the real authority. For a research-grade catalogue the next step is to replace
Wikipedia with the editions and museum or university pages cited there.

## Where sources disagree

- **Loki**: called a god in the lead of his article, but counted among the jötnar and classed as a
  trickster by many scholars. I used `kind: "trickster"`.
- **Danu**: the mother goddess implied by "Tuatha Dé Danann" is not securely attested; the name may
  be a medieval back-formation from the collective.
- **Belobog**: attested only indirectly, and the light/dark pair with Chernobog may be a later
  literary construction. Chernobog has the better attestation.
- **Lada and Živa**: whether these were pre-Christian deities or later folklore and reconstruction
  is disputed; both are retained with that caveat.
- **Rod**: whether a supreme creator or a minor fate/household spirit is debated.
- **Svantevit and Triglav**: whether the Rügen Svetovid and the Polabian three-headed Triglav are
  one figure or two is unresolved.
- **Urtzi**: some scholars treat the Basque sky god as a medieval or modern construct rather than
  an ancient deity.
- **Mari**: her consort is given as Sugaar in some regions and as Maju or other figures elsewhere;
  the cycle varies by valley.
- **Erlkönig**: Herder rendered Danish *elverkonge* ("elf-king") as "alder-king"; the figure's
  origin and Goethe's role are debated.
- **Holda and Perchta**: one goddess or two related figures is disputed; both are often derived
  from a single winter/spinning figure.
- **Medeina**: possibly the same as Žvorūna; the identification is debated.
- **Giltinė**: treated as a goddess by some sources and as a death hag or demon by others.
- **Dievas**: an active supreme god or a withdrawn *deus otiosus* is disputed.
- **Krampus**: claims of pre-Christian origin are speculative; the figure is securely attested only
  in early-modern Alpine custom.
- **Lilith**: Mesopotamian and Jewish in origin, not native European; included only because she
  appears throughout European demonology.
- **Behemoth and Dagon**: biblical and Near Eastern beings later catalogued as demons; "demon" is a
  later classification, not their original status.
- **Banshee**: the etymology from *bean sídhe* and any link to the Morrígan are debated.
- **Horagalles and Ipmil**: Sami names and attributes were shaped by contact with Norse Thor and the
  Christian God; the older layers are uncertain, and much Sami material was recorded by
  missionaries whose reliability is questioned.
- **Disposition of the grimoire demons**: the texts present them as dangerous, but several (Buer,
  Marbas, Amon, Paimon, Stolas) are described as teaching or healing. I marked those `"ambivalent"`
  rather than flattening them to `"malevolent"`.
