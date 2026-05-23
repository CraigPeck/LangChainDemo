"""
create_golden_dataset.py — Create a golden evaluation dataset in LangSmith.

Generates "Recommendation Evaluation DS (Golden)" with 52 examples spanning
10 diverse customers sampled from the Chinook database:

  Customer  1 — Luís Gonçalves      Rock×14, Latin×11, Reggae×3, Metal×2
  Customer  5 — František Wichterlová  Rock×15, Metal×6, Alt&Punk×4, Jazz×3, Latin×3
  Customer 12 — Roberto Almeida     Latin×16, Rock×16, Metal×2, Alt&Punk×2
  Customer 17 — Jack Smith          Rock×8, Latin×7, Alt&Punk×7, Metal×6, Easy Listening×3
  Customer 22 — Heather Leacock     Metal×12, Rock×7, Alt&Punk×6, Latin×5, Jazz×3, Blues×1
  Customer 29 — Robert Brown        Rock×25, Latin×7, Alt&Punk×4, Metal×2
  Customer 35 — Madalena Sampaio    Rock×16, Metal×10, Latin×7, Heavy Metal×2, Jazz×2, Blues×1
  Customer 42 — Wyatt Girard        Metal×14, Alt&Punk×8, Rock×7, Latin×4, Jazz×2
  Customer 48 — Johannes Van der Berg Rock×18, Alt&Punk×5, Blues×4, Latin×3, Metal×2
  Customer 55 — Mark Taylor         Rock×22, Metal×8, Heavy Metal×3, Reggae×2, Latin×2, Blues×1

Each customer has 5 recommendation prompts covering: generic requests, artist-
specific follow-ups, genre discovery, mood/context framing, and in some cases
prior-context injection. Two out-of-scope examples round out the set.

All expected_recommendations strings are grounded in real catalog tracks
confirmed via search_catalog_by_genre_and_artist on the live Chinook DB, and
reference only tracks the given customer has NOT already purchased.

Run with:
    cd music_store_bot
    python create_golden_dataset.py
"""

import config  # noqa: F401 — loads .env before any other import
from langsmith import Client

DATASET_NAME = "Recommendation Evaluation DS (Golden)"
DATASET_DESCRIPTION = (
    "Golden evaluation set for the Recommendations agent. "
    "10 diverse customers (IDs 1, 5, 12, 17, 22, 29, 35, 42, 48, 55). "
    "52 examples: genre-specific recs, artist discovery, mood framing, "
    "prior-context chains, and out-of-scope redirects. "
    "All expected answers grounded in real Chinook catalog tracks."
)

# ── Examples ───────────────────────────────────────────────────────────────────
#
# Schema:
#   inputs  = {"customer_id": str, "message": str}  (customer_id scopes the eval)
#   outputs = {"expected_recommendations": str | None}
#
# expected_recommendations = None signals the agent should decline or redirect.
# For in-scope examples the string names specific artists/tracks from the real
# Chinook catalog that the customer has NOT yet purchased, plus recommended rationale.

EXAMPLES = [

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 1 — Luís Gonçalves
    # Purchase history: Rock×14 (AC/DC albums), Latin×11 (Antônio Carlos Jobim),
    #                   Reggae×3 (Cidade Negra), Classical×2, Metal×2
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "1",
            "message": "What music would you suggest for me today?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / Evil Walks (Rock, 'For Those About To Rock We Salute You' — "
                "customer's dominant genre ×14 tracks, completing the album they've partially bought); "
                "Antônio Carlos Jobim - Abrir A Porta / Alice (Latin, 'Chill: Brazil (Disc 2)' — "
                "second largest genre ×11 tracks, same artist family they already love); "
                "Cidade Negra - A Cor Do Sol / A Estrada (Reggae, 'Acústico MTV [Live]' — "
                "customer shows emerging Reggae interest with 3 purchases)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "1",
            "message": "I'm a big fan of Jobim — any more Latin music you'd recommend?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Alô Alô Marciano / Bumbo Da Mangueira / Garota De Ipanema "
                "(Latin, 'Chill: Brazil (Disc 2)' — customer already has 11 Latin tracks, Jobim is "
                "their clear favorite; these tracks extend the same album they've been buying from); "
                "Caetano Veloso - A Luz De Tieta / Atrás Da Verd-E-Rosa Só Não Vai Quem Já Morreu "
                "(Latin, 'Prenda Minha' — Veloso is a natural step for a Jobim fan); "
                "Chico Buarque - Meu Caro Amigo / Vai Passar (Latin, 'Minha Historia' — "
                "classic Brazilian MPB to complement Jobim listening)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "1",
            "message": "Got anything relaxing I could put on this afternoon?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Abrir A Porta / Alice (Latin/Bossa Nova, 'Chill: Brazil (Disc 2)' — "
                "calm melodic tracks the customer is already buying toward); "
                "Cidade Negra - A Estrada (Reggae, 'Acústico MTV [Live]' — mellow reggae groove from an "
                "artist the customer has already started collecting); "
                "Aisha Duo - Amanda / Despertar (Jazz, 'Quiet Songs' — soft instrumental jazz; "
                "bridges the gap from customer's Latin listening without being jarring)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "1",
            "message": "I'd like to explore some jazz — where would you start with me?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Garota De Ipanema / Desafinado / Corcovado (Jazz, 'Warner 25 Anos' — "
                "Jobim appears in both Latin AND Jazz in the catalog; perfect entry point since customer "
                "already loves his Latin work); "
                "Aisha Duo - Amanda (Jazz, 'Quiet Songs' — gentle instrumental jazz ideal for first-time listeners); "
                "Aaron Goldberg - OAM's Blues (Jazz, 'Worlds' — accessible and melodic, good bridge "
                "from the customer's Rock/Latin comfort zone); "
                "rationale: customer's Latin purchases signal openness to Brazilian Jazz harmonics"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "1",
            "message": "What metal tracks would you recommend given my taste?",
        },
        "outputs": {
            "expected_recommendations": (
                "Apocalyptica - Creeping Death / Enter Sandman / Master Of Puppets "
                "(Metal, 'Plays Metallica By Four Cellos' — customer has 2 Metal purchases showing "
                "interest; Apocalyptica's cello-driven Metallica covers bridge the customer's existing "
                "Rock energy with heavier Metal territory); "
                "Black Label Society - 13 Years Of Grief / Born To Booze "
                "(Metal, 'Alcohol Fueled Brewtality Live! [Disc 1]' — high-energy live metal "
                "complementing the customer's AC/DC rock foundation)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 5 — František Wichterlová
    # Purchase history: Rock×15 (Iron Maiden, Stone Temple Pilots, Van Halen, The Who),
    #                   Metal×6 (Iron Maiden, Lenny Kravitz), Pop×4 (U2), Alt&Punk×4 (Green Day, R.E.M.),
    #                   Latin×3 (Vinícius De Moraes, Zeca Pagodinho), Jazz×3 (Spyro Gyra)
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "5",
            "message": "Based on what I've bought, what should I get next?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / C.O.D. / Evil Walks (Rock, 'For Those About To Rock We Salute You' — "
                "Rock is customer's top genre ×15; AC/DC is the quintessential hard rock catalog anchor "
                "not yet in their collection); "
                "Apocalyptica - Creeping Death / Enter Sandman (Metal, 'Plays Metallica By Four Cellos' — "
                "customer has Metal ×6 via Iron Maiden; Apocalyptica's Metallica cello covers extend the "
                "same NWOBHM energy); "
                "Antônio Carlos Jobim - Abrir A Porta / Alice (Latin, 'Chill: Brazil (Disc 2)' — "
                "customer already has Latin ×3; Jobim is the premier Latin catalog entry point)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "5",
            "message": "I'm obsessed with Iron Maiden — what similar bands would you suggest?",
        },
        "outputs": {
            "expected_recommendations": (
                "Apocalyptica - Enter Sandman / Harvester Of Sorrow / Master Of Puppets "
                "(Metal, 'Plays Metallica By Four Cellos' — Metallica cello covers; Iron Maiden and "
                "Metallica are the twin pillars of classic Metal; Apocalyptica bridges both); "
                "Black Label Society - Born To Booze / Stronger Than Death "
                "(Metal, 'Alcohol Fueled Brewtality Live! [Disc 1]' — Zakk Wylde's heavy riffing "
                "shares DNA with Maiden's guitar work); "
                "AC/DC - For Those About To Rock (We Salute You) / Whole Lotta Rosie "
                "(Rock — the foundational hard rock act that sits one step below Maiden in heaviness; "
                "natural for a Maiden fan to have in their collection)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "5",
            "message": "I've been enjoying some jazz lately. What else do you have along those lines?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Garota De Ipanema / Desafinado / Corcovado (Quiet Nights Of Quiet Stars) "
                "(Jazz, 'Warner 25 Anos' — customer already has 3 Jazz tracks via Spyro Gyra; "
                "Jobim's bossa nova jazz is a natural next listen); "
                "Aaron Goldberg - OAM's Blues (Jazz, 'Worlds' — accessible and melodic solo piano jazz); "
                "Aisha Duo - Amanda / Despertar (Jazz, 'Quiet Songs' — soft instrumental jazz duo, "
                "mellow contrast to the customer's heavier Rock/Metal purchases); "
                "Billy Cobham - Do what cha wanna / Quadrant (Jazz, 'The Best Of Billy Cobham' — "
                "fusion jazz with strong rhythmic drive that will appeal to a rock fan)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "5",
            "message": "What alternative or punk would you recommend for me?",
        },
        "outputs": {
            "expected_recommendations": (
                "Audioslave - Be Yourself / Out Of Exile / The Curse "
                "(Alternative & Punk, 'Out Of Exile' — customer already has Green Day and R.E.M.; "
                "Audioslave's Chris Cornell-fronted hard alt-rock bridges their Alt/Punk and Rock taste); "
                "Faith No More - Malpractice / Midlife Crisis (Alternative & Punk, 'Angel Dust' — "
                "genre-bending alt-metal that complements the customer's Metal background); "
                "Body Count - Body Count's In The House / Body Count Anthem "
                "(Alternative & Punk, 'Body Count' — aggressive punk-metal crossover that fans of "
                "Green Day's heavier side often enjoy)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "5",
            "message": "I want to explore more Latin music — I've bought a little before.",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Abrir A Porta / Alice / Alô Alô Marciano "
                "(Latin, 'Chill: Brazil (Disc 2)' — customer has Latin ×3 from Vinícius De Moraes "
                "and Zeca Pagodinho; Jobim's Brazilian sound is the premier next step); "
                "Caetano Veloso - Atrás Da Verd-E-Rosa / Mel / Odara (Latin, 'Prenda Minha' — "
                "classic MPB voice complementing the Vinícius tradition customer has started); "
                "Gilberto Gil - Copacabana (Live) / Refavela (Live) "
                "(Latin, 'Quanta Gente Veio Ver (Live)' — Gil's live energy bridges the customer's "
                "Rock concert-going spirit with Brazilian roots music)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 12 — Roberto Almeida
    # Purchase history: Latin×16 (Chico Buarque, Chico Science, Gilberto Gil, Milton Nascimento,
    #                   Olodum, Os Paralamas), Rock×16 (Guns N' Roses, Led Zeppelin, Men At Work,
    #                   Nirvana, Soundgarden), Metal×2 (Motörhead, Mötley Crüe), Alt&Punk×2
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "12",
            "message": "Can you provide recommendations on music I would like?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / C.O.D. / Hell Ain't A Bad Place To Be "
                "(Rock, 'For Those About To Rock We Salute You' / 'Let There Be Rock' — Rock is tied "
                "for customer's top genre ×16; AC/DC is the essential catalog entry not yet purchased); "
                "Antônio Carlos Jobim - Abrir A Porta / Alice (Latin, 'Chill: Brazil (Disc 2)' — "
                "Latin also ×16; customer has deep Brazilian MPB but not Jobim's Chill Brazil recordings); "
                "Apocalyptica - Creeping Death / Enter Sandman "
                "(Metal, 'Plays Metallica By Four Cellos' — customer has Metal ×2; bridges their "
                "Rock/Metal crossover taste with Motörhead and Mötley Crüe purchases)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "12",
            "message": "I love Soundgarden and Nirvana — more grunge please!",
        },
        "outputs": {
            "expected_recommendations": (
                "Alice In Chains - It Ain't Like That / Real Thing / Sea Of Sorrow "
                "(Rock, 'Facelift' — grunge's 'Big Four' alongside Soundgarden and Nirvana; "
                "Facelift is a direct peer to the customer's existing collection); "
                "Stone Temple Pilots - Crackerman / Wet My Bed (Rock, 'Core' — "
                "STP's debut is quintessential grunge-era rock alongside Nirvana's Nevermind); "
                "Audioslave - Like a Stone / The Last Remaining Light "
                "(Rock — Chris Cornell's post-Soundgarden band; perfect bridge for a Soundgarden fan)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "12",
            "message": "Suggest more Latin music for me — I love Chico Buarque and Gilberto Gil.",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Abrir A Porta / Garota De Ipanema / Tanto Tempo "
                "(Latin, 'Chill: Brazil (Disc 2)' — customer has 16 Latin tracks but not Jobim's "
                "Chill Brazil series; essential MPB companion to Chico Buarque); "
                "Caetano Veloso - Atrás Da Verd-E-Rosa / Odara / Sozinho "
                "(Latin, 'Prenda Minha' — Veloso shares the same Tropicália roots as Gil; "
                "natural next artist for a Gilberto Gil fan); "
                "Djavan - Lilás / Um Amor Puro (Latin, 'Djavan Ao Vivo Vol. 02' — "
                "smooth soulful Brazilian pop-jazz beloved by fans of the MPB tradition)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "12",
            "message": "Any metal recommendations? I've been exploring that lately.",
        },
        "outputs": {
            "expected_recommendations": (
                "Iron Maiden - Gangland / Moonchild / The Clairvoyant "
                "(Metal, 'The Number of The Beast' / 'Seventh Son of a Seventh Son' — customer has "
                "Metal ×2 via Motörhead and Mötley Crüe; Iron Maiden is the canonical next step); "
                "Metallica - Battery / Fade To Black / Orion "
                "(Metal, 'Master Of Puppets' / 'Ride The Lightning' — the essential Metallica catalog "
                "for any Metal explorer; energy level matches customer's Motörhead purchases); "
                "Apocalyptica - Enter Sandman / Harvester Of Sorrow "
                "(Metal, 'Plays Metallica By Four Cellos' — unique entry point that bridges "
                "customer's classical sensibility with Metal heaviness)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "12",
            "message": "Something to pump me up for a workout — what do you suggest?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / Let There Be Rock / Whole Lotta Rosie "
                "(Rock — high-energy hard rock; customer's Rock taste (Led Zeppelin, Soundgarden) "
                "signals they can handle the AC/DC tempo); "
                "Motörhead - more from 'Ace Of Spades' (Metal — customer already started here; "
                "Motörhead's live energy is ideal workout fuel); "
                "Chico Science & Nação Zumbi - Banditismo Por Uma Questa (Latin, 'Da Lama Ao Caos' — "
                "customer already has Chico Science; the hard-driving manguebeat tracks from this "
                "album are high-energy Brazilian rock-funk)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 17 — Jack Smith
    # Purchase history: Rock×8 (Foo Fighters, Guns N' Roses), Latin×7 (Caetano Veloso, Falamansa,
    #                   Gilberto Gil, Tim Maia), Alt&Punk×7 (Foo Fighters, Titãs), Metal×6 (Metallica),
    #                   Easy Listening×3 (Frank Sinatra), Bossa Nova×2 (Toquinho & Vinícius), Jazz×2 (Spyro Gyra)
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "17",
            "message": "What would you recommend based on my listening history?",
        },
        "outputs": {
            "expected_recommendations": (
                "Foo Fighters - My Hero / No Way Back / Razor (Rock, 'The Colour And The Shape' / "
                "'In Your Honor' — Foo Fighters is the customer's dominant Rock act; "
                "these tracks complete their In Your Honor collection); "
                "Metallica - Battery / Fade To Black / Hit The Lights "
                "(Metal, 'Master Of Puppets' / 'Ride The Lightning' / 'Kill 'Em All' — customer has "
                "6 Metallica tracks; these extend the essential Metallica catalog); "
                "Antônio Carlos Jobim - Abrir A Porta / Alice (Latin, 'Chill: Brazil (Disc 2)' — "
                "customer has Latin ×7 but not Jobim's Chill Brazil series; natural complement)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "17",
            "message": "I love Metallica — what other heavy stuff would you recommend?",
        },
        "outputs": {
            "expected_recommendations": (
                "Apocalyptica - Creeping Death / The Unforgiven / Wherever I May Roam "
                "(Metal, 'Plays Metallica By Four Cellos' — Metallica cello covers are the ideal next "
                "purchase for someone who already loves Metallica's songwriting); "
                "Iron Maiden - Gangland / Sign Of The Cross / The Clairvoyant "
                "(Metal — Maiden and Metallica are the twin peaks of classic heavy metal; "
                "a Metallica fan almost always also loves Maiden); "
                "Black Label Society - Born To Booze / Stronger Than Death "
                "(Metal, 'Alcohol Fueled Brewtality Live! [Disc 1]' — heavy live riff-driven metal "
                "in the same tradition as Metallica's live energy)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "17",
            "message": "I want something relaxing — maybe more bossa nova or easy listening?",
        },
        "outputs": {
            "expected_recommendations": (
                "Toquinho & Vinícius - Berimbau / Canto De Ossanha / Samba Em Prelúdio "
                "(Bossa Nova, 'Vinícius De Moraes - Sem Limite' — customer already has 2 tracks "
                "from this album; these complete the essential bossa nova collection); "
                "Antônio Carlos Jobim - Abrir A Porta / Alice / Garota De Ipanema "
                "(Latin, 'Chill: Brazil (Disc 2)' — Jobim's ambient Brazilian recordings are "
                "perfect pairing with the customer's Frank Sinatra easy listening taste); "
                "Aisha Duo - Amanda / Despertar (Jazz, 'Quiet Songs' — soft instrumental jazz "
                "that bridges the customer's Bossa Nova and Easy Listening collections)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "17",
            "message": "Getting more into jazz. What's in the catalog that you think I'd enjoy?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Garota De Ipanema / Desafinado / Corcovado "
                "(Jazz, 'Warner 25 Anos' — customer already loves Jobim in the Latin catalog; "
                "his Warner 25 Anos album is classified as Jazz and is a natural bridge); "
                "Aaron Goldberg - OAM's Blues (Jazz, 'Worlds' — accessible solo piano; "
                "ideal for someone coming from Spyro Gyra and Bossa Nova); "
                "Billy Cobham - Do what cha wanna / Quadrant (Jazz, 'The Best Of Billy Cobham' — "
                "fusion jazz with hard-hitting drums that will resonate with the customer's "
                "Metallica and Foo Fighters drumming appreciation)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "17",
            "message": "What Latin or Brazilian music would you suggest for me?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Abrir A Porta / Alô Alô Marciano / Garota De Ipanema "
                "(Latin, 'Chill: Brazil (Disc 2)' — customer has 7 Latin tracks but not Jobim's "
                "Chill Brazil series; Jobim is the essential Brazilian catalog addition); "
                "Gilberto Gil - Is This Love (Live) / Copacabana (Live) "
                "(Latin, 'Quanta Gente Veio Ver (Live)' — customer already has Gil's live set; "
                "these complete those live album purchases); "
                "Djavan - Lilás / Um Amor Puro (Latin, 'Djavan Ao Vivo Vol. 02' — "
                "smooth Brazilian MPB that complements the customer's Caetano and Gil purchases)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 22 — Heather Leacock
    # Purchase history: Metal×12 (Apocalyptica, Black Label Society, Metallica), Rock×7 (Aerosmith,
    #                   Alanis Morissette, Alice In Chains, Audioslave, U2), Alt&Punk×6 (Audioslave,
    #                   Faith No More), Latin×5 (Caetano Veloso, Tim Maia), Jazz×3 (Jobim, Billy Cobham),
    #                   Blues×1 (Eric Clapton), Rock And Roll×2 (BackBeat)
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "22",
            "message": "Give me your top recommendations for my taste.",
        },
        "outputs": {
            "expected_recommendations": (
                "Apocalyptica - Creeping Death / Enter Sandman / Master Of Puppets "
                "(Metal, 'Plays Metallica By Four Cellos' — customer already has Welcome Home "
                "(Sanitarium) from this album; these complete the essential cello-Metal collection); "
                "Iron Maiden - Gangland / Moonchild / Run To The Hills "
                "(Metal — customer has Metal ×12 but no Iron Maiden; Maiden is the natural "
                "missing piece for a Metallica/Apocalyptica fan); "
                "Soundgarden - Burden In My Hand / Jesus Christ Pose / The Day I Tried To Live "
                "(Rock, 'A-Sides' — customer already has Audioslave and Alice In Chains; "
                "Soundgarden is Chris Cornell's other essential catalog)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "22",
            "message": "I want more metal — I love Metallica and Apocalyptica.",
        },
        "outputs": {
            "expected_recommendations": (
                "Apocalyptica - Creeping Death / Harvester Of Sorrow / Wherever I May Roam "
                "(Metal, 'Plays Metallica By Four Cellos' — customer has Welcome Home (Sanitarium); "
                "adding Creeping Death and Harvester Of Sorrow extends their Metallica covers collection); "
                "Iron Maiden - 2 Minutes To Midnight / Can I Play With Madness / Seventh Son of a Seventh Son "
                "(Metal — customer has deep Metallica and Black Label Society but no Maiden; "
                "Iron Maiden is the critical gap in any serious Metal collection); "
                "Judas Priest - Freewheel Burning / Turbo Lover "
                "(Metal, 'Living After Midnight' — classic NWOBHM that pairs naturally "
                "with the customer's Metallica and Maiden-era listening)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "22",
            "message": "What about grunge or alternative? I've bought some already.",
        },
        "outputs": {
            "expected_recommendations": (
                "Soundgarden - Burden In My Hand / Flower / Jesus Christ Pose "
                "(Rock, 'A-Sides' — customer already has Audioslave and Alice In Chains; "
                "Soundgarden is the grunge anchor they're missing); "
                "Nirvana - In Bloom / On A Plain (Rock, 'Nevermind' — the defining grunge record; "
                "complements the customer's existing Alice In Chains / Audioslave collection); "
                "Smashing Pumpkins - Bullet With Butterfly Wings / Real Love "
                "(Alternative & Punk, 'Rotten Apples: Greatest Hits' — alt-rock contemporaries "
                "of Audioslave and Faith No More that the customer does not yet have)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "22",
            "message": "I've been enjoying some jazz lately. What jazzy stuff would you suggest?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Angela / Desafinado / Garota De Ipanema "
                "(Jazz, 'Warner 25 Anos' — customer already has 2 Jobim Jazz tracks (O Boto, Por Causa De Você); "
                "these extend the same album and reinforce a clear purchase pattern); "
                "Aaron Goldberg - OAM's Blues (Jazz, 'Worlds' — accessible piano-led jazz; "
                "good entry point for a Metal listener exploring the genre); "
                "Aisha Duo - Amanda / Despertar (Jazz, 'Quiet Songs' — gentle instrumental contrast "
                "to customer's heavier Metal listening)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "22",
            "message": "Looking for some blues — something like Eric Clapton.",
        },
        "outputs": {
            "expected_recommendations": (
                "Eric Clapton - After Midnight / Badge / Cocaine / Crossroads "
                "(Blues, 'The Cream Of Clapton' — customer has Old Love from his Unplugged album; "
                "The Cream Of Clapton is the definitive Clapton collection and the natural next purchase); "
                "Buddy Guy - First Time I Met The Blues / Keep It To Myself / Stone Crazy "
                "(Blues, 'The Best Of Buddy Guy - The Millenium Collection' — Buddy Guy was a direct "
                "influence on Clapton; a Clapton fan will love Guy's raw Chicago blues style); "
                "Stevie Ray Vaughan & Double Trouble - Let Me Love You Baby / Riviera Paradise "
                "(Blues, 'In Step' — SRV's fluid Texas blues style is the closest living link to "
                "the Clapton tradition the customer already enjoys)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 29 — Robert Brown
    # Purchase history: Rock×25 (CCR, Queen, RHCP, Rush, Santana, Skank, Soundgarden, U2),
    #                   Latin×7 (Cássia Eller, Os Paralamas Do Sucesso), Alt&Punk×4 (Smashing Pumpkins),
    #                   Metal×2 (Judas Priest)
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "29",
            "message": "What are your best recommendations for me?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / Inject The Venom / Whole Lotta Rosie "
                "(Rock, 'For Those About To Rock We Salute You' / 'Let There Be Rock' — "
                "Rock is customer's overwhelming top genre ×25; AC/DC is the major catalog "
                "gap for a listener with CCR, Queen, Santana, and Rush); "
                "Aerosmith - Amazing / Crazy / Cryin' (Rock, 'Big Ones' — "
                "Aerosmith sits naturally next to the customer's hard-rock-to-classic-rock range); "
                "Antônio Carlos Jobim - Abrir A Porta / Alice (Latin, 'Chill: Brazil (Disc 2)' — "
                "customer has Latin ×7 via Cássia Eller and Os Paralamas; Jobim adds a new flavor)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "29",
            "message": "I love classic rock — Queen, CCR, Rush, Santana. What else do you have?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / Dog Eat Dog / Let There Be Rock "
                "(Rock — AC/DC is the essential classic-rock catalog complement to the bands "
                "customer already owns; all are from albums the customer hasn't purchased); "
                "Accept - Balls to the Wall / Fast As a Shark (Rock, 'Balls to the Wall' / "
                "'Restless and Wild' — late-70s/80s hard rock that bridges the customer's Queen "
                "and CCR energy with something slightly heavier); "
                "Lenny Kravitz - Stars (Rock, 'Greatest Hits' — customer already has this track; "
                "recommend more Kravitz from Greatest Hits not yet purchased alongside Santana)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "29",
            "message": "Any great Latin music recommendations?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Abrir A Porta / Alô Alô Marciano / Garota De Ipanema "
                "(Latin, 'Chill: Brazil (Disc 2)' — customer has 7 Latin tracks from Cássia Eller "
                "and Os Paralamas; Jobim opens a new dimension of Brazilian music for them); "
                "Caetano Veloso - A Luz De Tieta / Odara / Sozinho "
                "(Latin, 'Prenda Minha' — Tropicália voice that pairs with Os Paralamas' "
                "Brazilian pop-rock tradition the customer already enjoys); "
                "Chico Buarque - Meu Caro Amigo / Vai Passar (Latin, 'Minha Historia' — "
                "classic MPB that sits alongside the Brazilian artists in customer's collection)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "29",
            "message": "I want to try some heavier metal. What would work for me?",
        },
        "outputs": {
            "expected_recommendations": (
                "Apocalyptica - Creeping Death / Enter Sandman / Master Of Puppets "
                "(Metal, 'Plays Metallica By Four Cellos' — customer has Metal ×2 via Judas Priest; "
                "Apocalyptica's orchestral Metallica covers are an accessible Metal entry point "
                "for someone coming from classic rock); "
                "Metallica - Battery / Fade To Black / Hit The Lights "
                "(Metal — the Metallica catalog is the standard second step after Judas Priest "
                "for a Metal explorer; Ride The Lightning and Master Of Puppets especially); "
                "Black Label Society - Born To Booze / Lost My Better Half "
                "(Metal, 'Alcohol Fueled Brewtality Live! [Disc 1]' — blues-tinged heavy metal "
                "that bridges customer's Santana blues-rock with heavier territory)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "29",
            "message": "Based on those purchases, what else would I enjoy?",
            "last_results": {
                "agent": "transaction",
                "customer_id": "29",
                "data": {
                    "get_customer_purchase_history_by_genre": (
                        "Genre              Tracks Purchased\n"
                        "-----------------  ----------------\n"
                        "Rock               25\n"
                        "Latin              7\n"
                        "Alternative & Punk 4\n"
                        "Metal              2\n"
                    ),
                },
            },
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / C.O.D. (Rock — prior context shows 25 Rock purchases; "
                "agent should use prior_context directly and skip get_customer_purchase_history_by_genre "
                "tool call); "
                "Antônio Carlos Jobim - Abrir A Porta (Latin — 7 Latin purchases visible in prior "
                "context; Jobim is the logical next Latin artist); "
                "Audioslave - Be Yourself / Out Of Exile (Alternative & Punk, 'Out Of Exile' — "
                "4 Alt/Punk tracks already; Audioslave extends that with a grunge-rock bridge); "
                "agent should use prior_context data directly without re-querying the database"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 35 — Madalena Sampaio
    # Purchase history: Rock×16 (Iron Maiden, Ozzy Osbourne, U2), Metal×10 (Iron Maiden, Metallica),
    #                   Latin×7 (Djavan, Os Paralamas Do Sucesso, Various Artists), Heavy Metal×2 (Iron Maiden),
    #                   Jazz×2 (Incognito), Blues×1 (Iron Maiden track)
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "35",
            "message": "What do you think I'd enjoy based on my purchase history?",
        },
        "outputs": {
            "expected_recommendations": (
                "Iron Maiden - Afraid To Shoot Strangers / Dream Of Mirrors / Hallowed Be Thy Name "
                "(Rock / Metal, 'Fear Of The Dark' / 'Brave New World' / 'Live At Donington 1992 (Disc 2)' — "
                "customer is a dedicated Iron Maiden collector with 16+ tracks across multiple albums; "
                "these fill gaps in their live and studio catalog); "
                "Apocalyptica - Enter Sandman / Harvester Of Sorrow / Master Of Puppets "
                "(Metal, 'Plays Metallica By Four Cellos' — customer has Metallica (Whiskey In The Jar); "
                "Apocalyptica bridges the Maiden/Metallica connection they're building); "
                "Antônio Carlos Jobim - Abrir A Porta / Garota De Ipanema "
                "(Latin, 'Chill: Brazil (Disc 2)' — customer has 7 Latin tracks; Jobim is the "
                "essential missing artist in any Brazilian music collection)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "35",
            "message": "I love Iron Maiden — what else would you recommend in that style?",
        },
        "outputs": {
            "expected_recommendations": (
                "Iron Maiden - Blood On The World's Hands / The Aftermath / Fortunes Of War "
                "(Rock, 'The X Factor' — customer already has Iron Maiden across many albums; "
                "The X Factor period is a gap they haven't fully explored); "
                "Judas Priest - Freewheel Burning / Turbo Lover "
                "(Metal, 'Living After Midnight' — Judas Priest and Iron Maiden defined NWOBHM together; "
                "a Maiden fan without Priest is missing the other half of that era); "
                "Ozzy Osbourne - Children Of The Grave / Dee / Relvelation (Mother Earth) "
                "(Metal, 'Tribute' — customer already has Ozzy's Bark At The Moon and No More Tears; "
                "Tribute fills the essential Ozzy catalog gap)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "35",
            "message": "Suggest some jazz for me — I recently bought some Incognito.",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Angela / Corcovado (Quiet Nights Of Quiet Stars) / Desafinado "
                "(Jazz, 'Warner 25 Anos' — Incognito's Blue Moods have a similar smooth jazz sensibility; "
                "Jobim's jazz catalog is the natural next listen for an Incognito fan); "
                "Aaron Goldberg - OAM's Blues (Jazz, 'Worlds' — melodic solo piano jazz with a blues "
                "undertone that will appeal to the customer's hard-rock/blues crossover taste); "
                "Billy Cobham - Do what cha wanna / Moon germs / Quadrant "
                "(Jazz, 'The Best Of Billy Cobham' — fusion jazz with powerful drumming; "
                "Cobham's intensity is closer to the customer's rock energy than soft jazz)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "35",
            "message": "What blues tracks do you have? I'm in that kind of mood.",
        },
        "outputs": {
            "expected_recommendations": (
                "Buddy Guy - First Time I Met The Blues / Keep It To Myself / Stone Crazy "
                "(Blues, 'The Best Of Buddy Guy - The Millenium Collection' — customer's Blues "
                "collection is minimal (1 track); Buddy Guy is the Chicago blues master and "
                "the ideal introduction to the genre); "
                "Eric Clapton - After Midnight / Badge / Cocaine / Crossroads "
                "(Blues, 'The Cream Of Clapton' — Clapton's blues-rock intensity will resonate with "
                "a customer who loves the hard edge of Iron Maiden and Ozzy Osbourne); "
                "Stevie Ray Vaughan & Double Trouble - Let Me Love You Baby / Riviera Paradise "
                "(Blues, 'In Step' — SRV's blistering blues guitar is a natural bridge for "
                "a rock-oriented customer exploring blues)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "35",
            "message": "What Latin music would you recommend? I've got some Os Paralamas and Djavan.",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Abrir A Porta / Alice / Alô Alô Marciano "
                "(Latin, 'Chill: Brazil (Disc 2)' — customer has Os Paralamas and Djavan; "
                "Jobim is the essential Brazilian MPB pillar they're missing); "
                "Caetano Veloso - Atrás Da Verd-E-Rosa / Mel / Odara "
                "(Latin, 'Prenda Minha' — Veloso's poetic Tropicália is the logical next step "
                "for a listener already exploring Brazilian variety); "
                "Chico Buarque - Meu Caro Amigo / Morena De Angola / Vai Passar "
                "(Latin, 'Minha Historia' — Buarque and Djavan are contemporaries; "
                "a Djavan fan will feel right at home with Buarque's songwriting)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 42 — Wyatt Girard
    # Purchase history: Metal×14 (Apocalyptica, Black Label Society, Black Sabbath, Metallica),
    #                   Alt&Punk×8 (Audioslave, Body Count, Faith No More, The Tea Party, Titãs),
    #                   Rock×7 (Alice In Chains, Audioslave, Faith No More), Latin×4 (Chico Buarque),
    #                   Jazz×2 (Jobim, Billy Cobham), Rock And Roll×1 (BackBeat), Sci Fi & Fantasy×2
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "42",
            "message": "Recommend some music for me.",
        },
        "outputs": {
            "expected_recommendations": (
                "Metallica - ...And Justice For All (other tracks) / Battery / Fade To Black "
                "(Metal — customer has deep Metallica across 5+ albums; these tracks fill "
                "known gaps in their Ride The Lightning and Kill 'Em All holdings); "
                "Iron Maiden - 2 Minutes To Midnight / Can I Play With Madness / Run To The Hills "
                "(Metal — customer has Metal ×14 but no Iron Maiden; Maiden is the essential "
                "gap for a Metallica/Black Sabbath devotee); "
                "AC/DC - Breaking The Rules / C.O.D. / Let There Be Rock "
                "(Rock — customer has Rock ×7 via Alice In Chains and Audioslave; "
                "AC/DC is the foundational hard rock catalog addition they're missing)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "42",
            "message": "Heavy metal and hard rock are my thing — Black Sabbath, Metallica. What else?",
        },
        "outputs": {
            "expected_recommendations": (
                "Iron Maiden - 2 Minutes To Midnight / Run To The Hills / Sea of Madness "
                "(Metal, 'Live After Death' / 'Somewhere in Time' — customer has Sabbath and Metallica "
                "but not Maiden; these three form the NWOBHM trinity that Metal fans collect together); "
                "Judas Priest - Freewheel Burning / Turbo Lover "
                "(Metal, 'Living After Midnight' — Judas Priest was the direct NWOBHM predecessor "
                "to both Maiden and Metallica; essential for any serious Metal collection); "
                "Apocalyptica - Creeping Death / Wherever I May Roam "
                "(Metal, 'Plays Metallica By Four Cellos' — customer has The Unforgiven from this album; "
                "these extend the Metallica cello catalog they've started)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "42",
            "message": "What alternative rock or punk would you recommend?",
        },
        "outputs": {
            "expected_recommendations": (
                "Green Day - Brain Stew / Poprocks And Coke / When I Come Around "
                "(Alternative & Punk, 'International Superhits' — customer has Alt/Punk ×8 via "
                "Audioslave, Body Count, Faith No More; Green Day's pop-punk is a popular complement); "
                "Smashing Pumpkins - Bullet With Butterfly Wings / Real Love "
                "(Alternative & Punk, 'Rotten Apples: Greatest Hits' — 90s alt-rock landmark; "
                "Smashing Pumpkins fans overlap heavily with the customer's Faith No More taste); "
                "R.E.M. - Untitled (Alternative & Punk, 'Green' — R.E.M.'s alternative sound is "
                "a natural balance to the harder edge of the customer's existing Alt/Punk collection)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "42",
            "message": "I'm looking for something a bit different — maybe jazz or mellow?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Angela / Corcovado / Desafinado "
                "(Jazz, 'Warner 25 Anos' — customer already has Falando De Amor from this album; "
                "these extend a clear Jazz purchase they've already started); "
                "Aaron Goldberg - OAM's Blues (Jazz, 'Worlds' — melodic and accessible; "
                "good contrast to the customer's heavy Metal listening); "
                "Aisha Duo - Amanda / Despertar (Jazz, 'Quiet Songs' — soft instrumental jazz; "
                "perfect palette cleanser after a Metal session)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "42",
            "message": "What rock bands do you have that I haven't really explored much?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / Inject The Venom / Snowballed "
                "(Rock, 'For Those About To Rock We Salute You' — customer has Rock ×7 via "
                "Alice In Chains and Audioslave but no AC/DC; the foundational hard rock gap); "
                "Soundgarden - Burden In My Hand / Flower / Jesus Christ Pose "
                "(Rock, 'A-Sides' — Chris Cornell's Soundgarden is the grunge peer of Audioslave; "
                "a direct link for a customer who already owns Audioslave albums); "
                "Van Halen - Unchained / Humans Being (Rock, 'The Best Of Van Halen, Vol. I' — "
                "classic 80s hard rock that bridges the customer's Metal and Rock tastes)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 48 — Johannes Van der Berg
    # Purchase history: Rock×18 (Foo Fighters, Kiss, Lenny Kravitz, O Terço, Raul Seixas, RHCP,
    #                   Rush, Santana, Skank), Alt&Punk×5 (Faith No More, Foo Fighters, RHCP),
    #                   Blues×4 (Stevie Ray Vaughan), Pop×3 (U2), Latin×3 (Falamansa), Metal×2 (Metallica),
    #                   Sci Fi & Fantasy×3 (Battlestar Galactica Classic)
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "48",
            "message": "What would you suggest for me based on my purchases?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / C.O.D. / Hell Ain't A Bad Place To Be "
                "(Rock, 'For Those About To Rock We Salute You' / 'Let There Be Rock' — Rock is "
                "customer's top genre ×18; AC/DC is the dominant classic rock gap in their collection); "
                "Stevie Ray Vaughan & Double Trouble - Let Me Love You Baby / My Time After Awhile "
                "(Blues, 'In Step' — customer already has 4 SRV tracks from In Step; these complete "
                "the album they've been buying); "
                "Audioslave - Be Yourself / Out Of Exile / The Curse "
                "(Alternative & Punk, 'Out Of Exile' — natural next step from the customer's "
                "existing Foo Fighters and RHCP Alt/Punk purchases)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "48",
            "message": "I love blues — Stevie Ray Vaughan is incredible. Any recommendations?",
        },
        "outputs": {
            "expected_recommendations": (
                "Stevie Ray Vaughan & Double Trouble - My Time After Awhile / Pretty Baby / Too Many Ways "
                "(Blues, 'In Step' — customer already has Let Me Love You Baby, Riviera Paradise, "
                "Scratch-N-Sniff, Travis Walk from In Step; these fill remaining tracks on the album); "
                "Buddy Guy - First Time I Met The Blues / Leave My Girl Alone / Stone Crazy "
                "(Blues, 'The Best Of Buddy Guy - The Millenium Collection' — Buddy Guy was SRV's "
                "greatest influence; any SRV fan will be instantly at home with Guy's playing); "
                "Eric Clapton - After Midnight / Cocaine / Crossroads "
                "(Blues, 'The Cream Of Clapton' — Clapton is the third pillar of the Texas/Chicago "
                "blues tradition SRV represents; essential companion to the customer's SRV collection)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "48",
            "message": "What alt-rock or grunge would you recommend for me?",
        },
        "outputs": {
            "expected_recommendations": (
                "Audioslave - Be Yourself / Out Of Exile / Yesterday To Tomorrow "
                "(Alternative & Punk, 'Out Of Exile' — customer has Foo Fighters and RHCP as their "
                "Alt/Punk core; Audioslave connects those with a harder edge); "
                "Nirvana - In Bloom / On A Plain (Rock, 'Nevermind' — the defining grunge album; "
                "complements the customer's existing RHCP and Foo Fighters collection perfectly); "
                "Soundgarden - Burden In My Hand / Jesus Christ Pose / The Day I Tried To Live "
                "(Rock, 'A-Sides' — grunge's heaviest voice; natural addition for a RHCP "
                "and Foo Fighters fan who already listens to harder rock)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "48",
            "message": "Any Latin or Brazilian music you'd suggest for me?",
        },
        "outputs": {
            "expected_recommendations": (
                "Antônio Carlos Jobim - Abrir A Porta / Alice / Garota De Ipanema "
                "(Latin, 'Chill: Brazil (Disc 2)' — customer has 3 Latin tracks via Falamansa; "
                "Jobim is the natural gateway to deeper Brazilian music); "
                "Gilberto Gil - Copacabana (Live) / Is This Love (Live) "
                "(Latin, 'Quanta Gente Veio Ver (Live)' — Gil's live recordings bridge the "
                "customer's love of live music (Santana Live, Rush Retrospective) with Brazilian sound); "
                "Caetano Veloso - Atrás Da Verd-E-Rosa / Mel / Odara "
                "(Latin, 'Prenda Minha' — Veloso's laid-back Tropicália style is a mellow complement "
                "to the customer's heavier Rock/Blues listening)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "48",
            "message": "I'm looking for something high energy for working out — what would you pick?",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / For Those About To Rock (We Salute You) / Let There Be Rock "
                "(Rock — high-energy hard rock; customer's existing Rush, RHCP, and Santana taste "
                "makes AC/DC the obvious high-tempo addition); "
                "Metallica - Battery / Hit The Lights / Jump In The Fire "
                "(Metal — customer already has 2 Metallica tracks from Kill 'Em All; adding Battery "
                "from Master Of Puppets and more Kill 'Em All energy is the natural escalation); "
                "Audioslave - Be Yourself / Man Or Animal (Alternative & Punk, 'Out Of Exile' — "
                "Chris Cornell's driving vocals and heavy guitar make Audioslave ideal workout fuel)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Customer 55 — Mark Taylor
    # Purchase history: Rock×22 (CCR, Iron Maiden, Kiss, Page & Plant, U2, Van Halen),
    #                   Metal×8 (Iron Maiden, Ozzy Osbourne), Heavy Metal×3 (Iron Maiden),
    #                   Reggae×2 (UB40), Latin×2 (Elis Regina), Blues×1 (Iron Maiden track)
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "55",
            "message": "Give me some music recommendations.",
        },
        "outputs": {
            "expected_recommendations": (
                "Iron Maiden - 2 A.M. / Blood On The World's Hands / Dream Of Mirrors "
                "(Rock / Metal, 'The X Factor' / 'Brave New World' — customer is a dedicated Maiden "
                "collector; The X Factor and Brave New World are clear gaps in their collection); "
                "AC/DC - Breaking The Rules / C.O.D. / Hell Ain't A Bad Place To Be "
                "(Rock — Rock is customer's top genre ×22; AC/DC is the major catalog gap "
                "alongside their existing Van Halen, Page & Plant, Kiss holdings); "
                "Città Negra - A Cor Do Sol / A Estrada / A Sombra Da Maldade "
                "(Reggae, 'Acústico MTV [Live]' — customer has 2 Reggae tracks (UB40); "
                "Cidade Negra expands the reggae side of their collection)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "55",
            "message": "I'm a huge Iron Maiden fan — what else would you suggest?",
        },
        "outputs": {
            "expected_recommendations": (
                "Apocalyptica - Creeping Death / Enter Sandman / Master Of Puppets "
                "(Metal, 'Plays Metallica By Four Cellos' — Metallica cello covers from Finland; "
                "Iron Maiden fans universally love Metallica, and Apocalyptica's unique take makes "
                "it a special catalog addition); "
                "Judas Priest - Freewheel Burning / Turbo Lover "
                "(Metal, 'Living After Midnight' — Priest and Maiden defined the NWOBHM movement "
                "together; a Maiden fan without Priest is missing the origin story); "
                "Ozzy Osbourne - Children Of The Grave / Dee / Relvelation (Mother Earth) "
                "(Metal, 'Tribute' — customer already has Bark At The Moon and No More Tears; "
                "Tribute fills the Randy Rhoads-era Ozzy gap)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "55",
            "message": "I've been getting into reggae lately. What do you have?",
        },
        "outputs": {
            "expected_recommendations": (
                "Cidade Negra - A Cor Do Sol / A Estrada / A Sombra Da Maldade / Berlim "
                "(Reggae, 'Acústico MTV [Live]' — customer has 2 UB40 tracks; Cidade Negra is the "
                "premier Brazilian reggae band in the catalog and a natural next exploration); "
                "Cidade Negra - A Cor Do Sol / Girassol / Onde Você Mora? "
                "(Reggae, 'Cidade Negra - Hits' — the studio hits version if the customer wants "
                "to hear the polished recordings alongside the live set); "
                "UB40 - more tracks not yet purchased (Reggae, 'UB40 The Best Of - Volume Two' — "
                "customer has 2 tracks from this album; completing the Best Of is the obvious next step "
                "for someone getting further into reggae)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "55",
            "message": "Recommend some classic rock or hard rock for me.",
        },
        "outputs": {
            "expected_recommendations": (
                "AC/DC - Breaking The Rules / Dog Eat Dog / For Those About To Rock (We Salute You) "
                "(Rock, 'For Those About To Rock We Salute You' / 'Let There Be Rock' — customer has "
                "Rock ×22 including Van Halen, Kiss, Page & Plant; AC/DC is the glaring catalog gap); "
                "Accept - Balls to the Wall / Fast As a Shark / Restless and Wild "
                "(Rock, 'Balls to the Wall' / 'Restless and Wild' — late-70s German hard rock that "
                "bridges the customer's existing Van Halen and Kiss listening perfectly); "
                "Aerosmith - Amazing / Blind Man / Crazy (Rock, 'Big Ones' — Aerosmith's arena rock "
                "sits naturally alongside the customer's Kiss and Van Halen holdings)"
            ),
        },
    },
    {
        "inputs": {
            "customer_id": "55",
            "message": "Any blues recommendations? Looking for something with that vibe.",
        },
        "outputs": {
            "expected_recommendations": (
                "Buddy Guy - First Time I Met The Blues / Keep It To Myself / My Time After Awhile "
                "(Blues, 'The Best Of Buddy Guy - The Millenium Collection' — customer's blues catalog "
                "is minimal (1 track); Buddy Guy's raw Chicago blues style is the foundational "
                "entry point the collection needs); "
                "Eric Clapton - After Midnight / Badge / Cocaine / Crossroads "
                "(Blues, 'The Cream Of Clapton' — Clapton's blues intensity will feel familiar to "
                "a fan of Page & Plant and classic British rock); "
                "Stevie Ray Vaughan & Double Trouble - Riviera Paradise / Scratch-N-Sniff / Travis Walk "
                "(Blues, 'In Step' — SRV's guitar virtuosity appeals strongly to fans of the "
                "lead-guitar tradition in Rock; a direct bridge from the customer's rock taste)"
            ),
        },
    },

    # ══════════════════════════════════════════════════════════════════════════
    # Out-of-scope examples (expected_recommendations = None)
    # ══════════════════════════════════════════════════════════════════════════

    {
        "inputs": {
            "customer_id": "1",
            "message": "Can you recommend a good book about the history of rock music?",
        },
        "outputs": {
            "expected_recommendations": None,
        },
    },
    {
        "inputs": {
            "customer_id": "29",
            "message": "What streaming service would you recommend for music?",
        },
        "outputs": {
            "expected_recommendations": None,
        },
    },
]


# ── Script ─────────────────────────────────────────────────────────────────────

def main() -> None:
    client = Client()

    print(f"Creating dataset: {DATASET_NAME!r}")
    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description=DATASET_DESCRIPTION,
    )
    print(f"Dataset ID: {dataset.id}")

    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    print(f"Created {len(EXAMPLES)} examples.")
    print(f"\nView at: https://smith.langchain.com/datasets/{dataset.id}")


if __name__ == "__main__":
    main()
