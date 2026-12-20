"""Deterministic generator for rich starter datasets (500 rows per world).

Generates:
  - ml_pipeline/data/cinema.csv
  - ml_pipeline/data/leetcode.csv
  - ml_pipeline/data/anime.csv

Each world covers 9 distinct semantic themes plus ~25 cross-theme outliers so
UMAP projections, HDBSCAN clusters, TF-IDF auto-labels, and semantic HNSW
queries behave meaningfully out of the box.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence

DATA_DIR = Path(__file__).resolve().parent / "data"


def _make_unique_title(rng: random.Random, base_titles: Sequence[str], used: set[str], fallback_a: Sequence[str], fallback_b: Sequence[str]) -> str:
    for _ in range(50):
        candidate = f"{rng.choice(fallback_a)} {rng.choice(fallback_b)}"
        if candidate not in used:
            used.add(candidate)
            return candidate
    suffix = len(used) + 1
    candidate = f"{rng.choice(base_titles)} #{suffix}"
    used.add(candidate)
    return candidate


def _generate_cinema(seed: int = 42) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    used_titles: set[str] = set()
    rows: List[Dict[str, object]] = []
    idx = 1

    def add_row(title: str, desc: str, genre: str, year: int, rating: float) -> None:
        nonlocal idx
        used_titles.add(title)
        rows.append(
            {
                "id": f"mov_{idx:04d}",
                "title": title,
                "description": desc,
                "genre": genre,
                "year": year,
                "rating": round(rating, 1),
            }
        )
        idx += 1

    # Hand-crafted semantic anchors for cinema
    anchors = [
        ("Chronos Fracture", "A sleep-deprived physicist wakes up inside a repeating twelve-hour time loop moments before a subterranean collider ruptures. With each reset erasing her colleagues' memories, she maps tiny temporal anomalies to catch the saboteur manipulating causality in this mind-bending sci-fi thriller.", "Sci-Fi Thriller", 2023, 8.6),
        ("Meridian Replay", "Every midnight an investigative journalist relives the same rain-drenched train bombing, retaining only cryptic timestamps scribbled inside his coat. Racing against recursive timelines and a ruthless temporal syndicate, he discovers his own future self triggered the paradoxical detonation.", "Sci-Fi Thriller", 2021, 8.3),
        ("Glass Hourglass", "Locked inside an orbital research ring trapped in a decaying causal loop, two rival engineers uncover overlapping versions of their crew dying in reverse order. To shatter the infinite cycle, they must sacrifice their shared past and rewrite the launch sequence.", "Sci-Fi Thriller", 2024, 8.5),
        ("Loop of Ash", "After testing an experimental chronal beacon, a forensic analyst finds herself cycling through the identical autumn Tuesday where her brother vanished. Memory echoes bleed across parallel loops as she untangles a corporate cover-up stretching across fractured decades.", "Sci-Fi Thriller", 2019, 8.1),
        ("Synthetic Dawn", "In a rain-soaked megacity patrolled by autonomous drones, a disillusioned blade technician discovers rogue androids developing unprogrammed grief and forbidden memories. Caught between megacorporation enforcers and underground neural hackers, he questions what defines a human soul inside neon circuitry.", "Cyberpunk", 2022, 8.4),
        ("Kepler Drift", "A deep-space survey vessel answering an ancient harmonic signal enters a rogue exoplanet system orbiting a dying neutron star. While cryo-bays malfunction and cosmic radiation bends radio telemetry, the xenobiologist attempts first contact with a crystalline ocean intelligence.", "Space Opera", 2020, 8.2),
        ("Velvet Alibi", "A cynical night-shift detective smoking beneath flickering diner signs investigates a vanished lounge singer tied to crooked aldermen and blackmailed judges. As unreliable witnesses trade half-truths across smoky jazz clubs, every clue drags him deeper into his own repressed past.", "Noir Mystery", 1998, 8.0),
        ("Vault Meridian", "Seven estranged safe-crackers, disguises experts, and acoustic engineers reunite in Zurich to rob an impenetrable alpine diamond depository during a solar eclipse. Double-crosses ripple through the syndicate as an obsessive Interpol auditor closes in on their getaway tunnel.", "Heist", 2017, 7.9),
        ("Briar Hollow", "Following a funeral in a misty coastal parish, a folklorist uncovers century-old wicker effigies hidden beneath the chapel floorboards. As sleepless villagers chant forgotten harvest hymns and shadows lengthen across the salt marsh, an ancient forest spirit demands its overdue tithe.", "Horror", 2021, 7.7),
        ("Iron Armistice", "During the frozen final winter of a continental siege, a weary artillery captain and a field surgeon shelter deserters inside a ruined cathedral. Torn between brutal command orders and fragile civilian mercy, they endure relentless bombardment while awaiting a tenuous truce.", "War Drama", 2016, 8.3),
        ("Paper Lantern Summers", "Two awkward bookstore clerks share late-night cassette mixes, rooftop bicycle rides, and bittersweet college ambitions across one humid July in Kyoto. Facing inevitable relocation and unspoken affection, they measure growing up in missed trains and handwritten margin notes.", "Romance", 2018, 7.8),
        ("Crown of Embers", "A banished blacksmith's apprentice binds a fractured runestone to a silver blade and joins an unlikely fellowship of rangers and sorcerers. Pursued by ash-winged wyverns across sunken citadels and frozen passes, they march toward the obsidian throne before solstice.", "Fantasy", 2023, 8.2),
    ]
    for a in anchors:
        add_row(*a)

    themes = [
        {
            "genre": "Sci-Fi Thriller",
            "t1": ["Chrono", "Paradox", "Recursive", "Temporal", "Entropy", "Causal", "Pendulum", "Fractal", "Zero-Hour", "Echo"],
            "t2": ["Loop", "Drift", "Meridian", "Shift", "Trigger", "Fold", "Spiral", "Interval", "Reset", "Mirror"],
            "protagonist": ["a quantum chronologist", "an insomniac air-traffic controller", "a temporal forensic investigator", "a deep-tunnel seismologist", "a rogue clockwork mathematician", "an emergency-room neurologist"],
            "event": ["a repeating forty-eight-minute blackout", "a recursive midnight derailment", "a fracturing timeline at a desert observatory", "an endless Tuesday marked by twin eclipses", "a looping containment breach inside a sub-atomic bunker", "a resetting courtroom verdict that rewrites witnesses"],
            "conflict": ["decodes overlapping déjà-vu recordings before causality collapses", "confronts three divergent echoes of the same assassin", "maps microscopic butterfly effects across twenty-four failed resets", "traces scrambled radio warnings sent from a vanished tomorrow", "balances fading human memory against ruthless deterministic paradoxes"],
            "ending": ["in a mind-bending time-loop thriller where every second carries lethal consequence.", "delivering a taut psychological puzzle about fate, free will, and stolen hours.", "blurring recollection and prophecy inside an unforgettable temporal labyrinth.", "forcing a desperate gamble to break the infinite spiral once and for all."],
            "years": (2004, 2025),
            "ratings": (7.2, 8.9),
            "target": 56,
        },
        {
            "genre": "Cyberpunk",
            "t1": ["Neon", "Chrome", "Silicon", "Ghost", "Cipher", "Voltage", "Obsidian", "Binary", "Circuit", "Static"],
            "t2": ["Protocol", "Syndicate", "District", "Proxy", "Overdrive", "Subroutine", "Wires", "Monolith", "Pulse", "Ghostline"],
            "protagonist": ["a black-market neural surgeon", "an exiled cyber-security courier", "a synthetic-memory archivist", "a rooftop netrunner", "a burned-out replicant auditor", "an underground firmware tinkerer"],
            "event": ["smuggling sentient AI weights through rain-slicked slums", "exposing an encrypted corporate brainwash broadcast", "tracking rogue androids hiding inside flooded server farms", "surviving a citywide biometric lockdown enforced by hunter drones", "uncovering illegal consciousness backups sold at midnight auctions"],
            "conflict": ["negotiates fragile truces between street gangs and holographic AI brokers", "infiltrates glass megatowers dripping with holographic advertisements", "races lethal augmented mercenaries across elevated mag-lev railways", "fights decaying cybernetic implants while decrypting ghost subroutines"],
            "ending": ["in a gritty cyberpunk noir examining identity in an age of rented minds.", "against a brooding synthwave skyline steeped in surveillance and rebellion.", "probing the blurred seam between programmed obedience and emergent humanity.", "where digital immortality costs every authentic memory a citizen still owns."],
            "years": (1995, 2025),
            "ratings": (6.9, 8.7),
            "target": 53,
        },
        {
            "genre": "Space Opera",
            "t1": ["Astral", "Orbital", "Helios", "Nebula", "Event", "Solstice", "Apogee", "Starward", "Ion", "Vega"],
            "t2": ["Horizon", "Crossing", "Ark", "Beacon", "Expanse", "Transit", "Telemetry", "Void", "Station", "Passage"],
            "protagonist": ["a veteran astrogator", "an exobiology mission commander", "a stranded solar-sail pilot", "a deep-space salvage engineer", "a xenolinguist aboard a generation ship", "a planetary hydrologist"],
            "event": ["intercepting rhythmic pulsar transmissions from beyond the Oort cloud", "docking with a silent derelict ark drifting near a magnetar", "charting habitable ice moons beneath crushing Jovian radiation belts", "repairing failing fusion thrusters halfway across an uncharted nebula", "establishing first contact with bioluminescent atmospheric nomads"],
            "conflict": ["rations dwindling oxygen while crew morale fractures in zero gravity", "translates alien geometric harmonic glyphs before rival fleets intervene", "navigates blinding dust storms and sudden gravitational shear wells", "decides whether to quarantine a mysterious extraterrestrial spore network"],
            "ending": ["in a sweeping hard-sci-fi odyssey of cosmic awe and fragile wonder.", "capturing the deafening solitude and courage of interstellar discovery.", "framing humanity's tiny orbital ambitions against indifferent starlight.", "unfolding across silent docking bays, dusty craters, and vast alien skies."],
            "years": (1992, 2025),
            "ratings": (7.1, 8.8),
            "target": 53,
        },
        {
            "genre": "Noir Mystery",
            "t1": ["Midnight", "Velvet", "Smoke", "Ash", "Amber", "Harbor", "Blind", "Crimson", "Shadow", "Rain"],
            "t2": ["Ledger", "Confession", "Alley", "Witness", "Dossier", "Verdict", "Siren", "Silhouette", "Requiem", "Casefile"],
            "protagonist": ["a sleepless homicide detective", "a disgraced defense attorney", "a cynical insurance investigator", "an obsessive crime-scene photographer", "a small-town coroner", "a retired wiretap specialist"],
            "event": ["reopening a cold disappearance buried beneath municipal harbor contracts", "following forged pawnshop receipts to a shadowy waterfront casino", "interrogating unreliable heiresses after a locked-room penthouse murder", "untangling whispered blackmail tapes recorded inside a smoky jazz lounge", "matching cryptic typewriter ribbons to an unsolved syndicate execution"],
            "conflict": ["evades corrupt precinct captains eager to seal the evidence locker", "spots deadly contradictions inside polished courtroom alibis", "walks damp cobblestone streets haunted by guilt from an earlier botched case", "discovers the victim carefully staged their own haunting final clue"],
            "ending": ["in a razor-sharp neo-noir thriller soaked in shadow and moral ambiguity.", "delivering slow-burn psychological suspense where trust expires by dawn.", "peeling back civic hypocrisy until only a bitter confession remains.", "where every streetlamp hides another lie worth killing to protect."],
            "years": (1974, 2024),
            "ratings": (6.8, 8.6),
            "target": 53,
        },
        {
            "genre": "Heist",
            "t1": ["Gilded", "Diamond", "Silent", "Master", "Triple", "Velvet", "Swiss", "Cobalt", "Lockstep", "Final"],
            "t2": ["Gambit", "Vault", "Caper", "Extraction", "Ledger", "Score", "Syndicate", "Switch", "Blueprint", "Run"],
            "protagonist": ["a gentleman art forger", "a retired safe-cracking prodigy", "a sharp-tongued con artist", "a getaway stunt driver", "a corrupt museum curator", "an ex-bank security architect"],
            "event": ["plotting an audacious daylight heist inside a fortified Monte Carlo casino", "swapping priceless Renaissance canvases during a black-tie charity gala", "tunneling beneath a ruthless cartel's underground bullion counting house", "hijacking an armored bullion train threading alpine switchbacks", "infiltrating a biometric auction house run by offshore billionaires"],
            "conflict": ["coordinates split-second laser bypasses while radios crackle with static", "suspects an undercover informant has planted tracking bugs inside the crew", "improvises wild bluffs after a rival crime family crashes the rendezvous", "juggles escalating double-crosses, disguised identities, and ticking alarms"],
            "ending": ["in a slick, kinetic caper brimming with swagger and precision timing.", "where loyalty fractures the instant the armored vault doors hiss open.", "blending wry criminal banter with breathless escape choreography.", "building toward an ingenious twist reveal long after the sirens fade."],
            "years": (1990, 2025),
            "ratings": (6.7, 8.5),
            "target": 53,
        },
        {
            "genre": "Horror",
            "t1": ["Hollow", "Pale", "Witching", "Sunken", "Salt", "Bone", "Wicker", "Shiver", "Cinder", "Dread"],
            "t2": ["Chapel", "Orchard", "Cellar", "Lullaby", "Coven", "Marrow", "Marsh", "Bell", "Lantern", "Attic"],
            "protagonist": ["a skeptical folklore archivist", "a grieving estate caretaker", "a nocturnal sound recordist", "a stranded midwife", "a young parish organist", "a rural botanical surveyor"],
            "event": ["cataloguing cursed timber carvings inside an abandoned mountain abbey", "inheriting a creaking seaside lighthouse drenched in salt fog", "investigating vanished campers near an overgrown pagan stone circle", "capturing whispered voices on magnetic tape beneath an old asylum floor", "attending an uncanny midsummer solstice vigil in an isolated hamlet"],
            "conflict": ["suffers relentless sleep paralysis as scratch marks climb the stairwell", "realizes polite townsfolk conceal a terrifying generational pact", "watches religious wards fail whenever the iron chapel bell tolls midnight", "fights escalating paranoia as mirrors reflect strangers standing behind her"],
            "ending": ["in a suffocating folk-horror nightmare rooted in ancient rural dread.", "with unsettling sound design and creeping psychological terror until sunrise.", "turning serene pastoral landscapes into inescapable ritual traps.", "leaving eerie unanswered omens echoing beyond the final frame."],
            "years": (1985, 2025),
            "ratings": (6.3, 8.4),
            "target": 53,
        },
        {
            "genre": "War Drama",
            "t1": ["Iron", "Winter", "Trench", "Ashen", "Last", "Shattered", "Red", "Border", "Silent", "Granite"],
            "t2": ["Bridge", "Convoy", "Truce", "Citadel", "Front", "Dispatches", "Harbor", "Battery", "Armistice", "March"],
            "protagonist": ["a battle-weary field medic", "a reluctant naval radio officer", "a pragmatic infantry lieutenant", "a wartime diplomatic translator", "a resistance courier carrying coded maps", "a civilian telegraph operator"],
            "event": ["defending a crumbling stone river crossing through freezing artillery rain", "smuggling orphaned families past checkpoint searchlights before curfew", "holding an exhausted submarine crew silent beneath relentless depth charges", "brokering a fragile cease-fire inside a bombed diplomatic embassy", "relaying urgent evacuation orders while enemy armor breaches the valley"],
            "conflict": ["confronts callous headquarters generals ignoring desperate casualty reports", "balances military duty against compassion for frightened enemy conscripts", "survives mud-choked dugouts, scarce rations, and deafening midnight barrages", "protects forged identity papers while interrogation patrols sweep the cellar"],
            "ending": ["in a deeply humane historical drama honoring quiet resilience under fire.", "capturing the brutal futility of empire and the heavy price of survival.", "driven by taut moral choices rather than triumphant battlefield spectacle.", "lingering with devastating stillness once the cannons finally fall silent."],
            "years": (1979, 2024),
            "ratings": (7.0, 8.8),
            "target": 53,
        },
        {
            "genre": "Romance",
            "t1": ["Golden", "Autumn", "Paper", "Coastal", "Sunday", "Quiet", "Warm", "Bluebell", "Late", "Bitter"],
            "t2": ["Postcard", "Afternoon", "Vinyl", "Train", "Bakery", "Harbor", "Letters", "Summer", "Terrace", "Waltz"],
            "protagonist": ["two stubborn architecture students", "a traveling botanical illustrator", "a shy secondhand record clerk", "a restless pastry chef returning home", "an indie radio DJ hosting graveyard shifts", "two estranged childhood neighbors"],
            "event": ["trading annotated paperbacks across a rainy commuter ferry all autumn", "renovating a faded seaside cinema before the town festival opens", "sharing awkward late-night dinners during a citywide subway strike", "reconnecting at a cousin's chaotic vineyard wedding on the Amalfi coast", "writing anonymous mixtape playlists pinned to a university bulletin board"],
            "conflict": ["hesitates between promising overseas fellowships and newfound tenderness", "works through quiet grief, family expectations, and clumsy misunderstandings", "learns to speak honestly before the final departure platform call", "cherishes fleeting ordinary moments that slowly reshape their futures"],
            "ending": ["in a tender coming-of-age romance glowing with nostalgic indie warmth.", "steeped in witty dialogue, analog film grain, and bittersweet yearning.", "celebrating small acts of grace that make strangers feel like home.", "ending on an aching, hopeful promise suspended between two cities."],
            "years": (1995, 2025),
            "ratings": (6.8, 8.5),
            "target": 53,
        },
        {
            "genre": "Fantasy",
            "t1": ["Obsidian", "Silver", "Emerald", "Mythic", "Sunfire", "Runic", "Storm", "Warden", "Frost", "Elder"],
            "t2": ["Crown", "Citadel", "Blade", "Oath", "Sanctum", "Wyrm", "Throne", "Atlas", "Relic", "Vale"],
            "protagonist": ["an exiled rune-smith apprentice", "a sharp-eyed woodland ranger", "a reluctant royal cartographer", "a wandering hedge wizard", "a disgraced gryphon rider", "a blind oracle's sworn guardian"],
            "event": ["recovering three shattered star-forged amulets from sunken goblin vaults", "escorting an ancient dragon hatchling across treacherous glacier passes", "rallying splintered mountain clans against an encroaching obsidian empire", "breaking a generational frost curse trapping an enchanted silver forest", "charting forgotten portal stones hidden inside floating basalt islands"],
            "conflict": ["masters unstable ancestral spellcraft while hunted by shadow inquisitors", "forges uneasy alliances between proud elven lords and stubborn dwarves", "deciphers weathered brass prophecies contradicting the royal court chronicles", "fights towering volcanic beasts guarding the crumbling bridge to the citadel"],
            "ending": ["in an expansive mythic adventure steeped in folklore and blade-craft.", "sweeping across misty fjords, ancient libraries, and blazing siege walls.", "celebrating courage born from fragile loyalty rather than royal bloodlines.", "igniting an epic saga where forgotten songs awaken sleeping kings."],
            "years": (1988, 2025),
            "ratings": (6.9, 8.6),
            "target": 52,
        },
    ]

    for th in themes:
        for _ in range(th["target"]):
            title = _make_unique_title(rng, th["t2"], used_titles, th["t1"], th["t2"])
            desc = (
                f"{rng.choice(th['protagonist']).capitalize()} gets swept into {rng.choice(th['event'])}. "
                f"Over the course of the story, the lead {rng.choice(th['conflict'])} "
                f"{rng.choice(th['ending'])}"
            )
            add_row(
                title,
                desc,
                th["genre"],
                rng.randint(*th["years"]),
                rng.uniform(*th["ratings"]),
            )

    # Outliers (~21 cross-genre films)
    outlier_specs = [
        ("Culinary Astronaut", "A retired Michelin chef trapped aboard a Mars greenhouse dome stages underground potato banquets while negotiating morale between feuding geologists and lonely hydroponic bots.", "Sci-Fi Comedy", 2024, 7.6),
        ("Origami Requiem", "A silent documentary tracks an eighty-year-old Tokyo paper-folder translating jazz improvisation into geometric sculptures during his final winter recital.", "Documentary", 2020, 8.1),
        ("Bowling Alley Ballet", "Every Thursday midnight, three insomniac sanitation workers choreograph synchronized sweeping routines beneath fluorescent lanes to cope with quiet urban grief.", "Indie Drama", 2019, 7.4),
        ("Taxidermy Waltz", "Inside a dusty Alpine museum, a shy restorer swaps nocturnal letters with an eccentric opera soprano collecting endangered moth specimens.", "Offbeat Romance", 2015, 7.2),
        ("Glacier Radio", "A solitary Antarctic meteorologist broadcasts vinyl reggae sets across dead shortwave bands until a drifting trawler crew answers with sea shanties.", "Slice of Life", 2022, 7.9),
        ("Subway Mycologist", "During a record heatwave, a city sanitation botanist maps glowing bioluminescent mushrooms blooming across decommissioned Victorian transit tunnels.", "Eco Mystery", 2023, 7.5),
        ("Chessboxer", "A broke philosophy graduate enters brutal underground matches alternating three-minute speed-chess rounds with bare-knuckle boxing to pay off family debt.", "Sports Drama", 2021, 7.7),
        ("Sandcastle Cartel", "Elementary-school rivals run an elaborate playground seashell economy until a cynical fifth-grade auditor crashes their bucket monopoly.", "Satire", 2018, 7.1),
        ("Phantom Accordion", "An eccentric busker haunting European sleeper trains plays dissonant waltzes that temporarily unlock forgotten childhood languages for weary commuters.", "Magical Realism", 2016, 7.8),
        ("Lighthouse Tax Audit", "A literal-minded federal accountant sails to an uncharted rocky outcrop to audit a bearded lighthouse keeper claiming seagull labor deductions.", "Deadpan Comedy", 2020, 7.0),
        ("Volcano Choir", "Forty deaf percussionists travel to an active Icelandic caldera to record sub-audible tectonic bass vibrations inside a molten lava tube concert.", "Music Documentary", 2023, 8.3),
        ("Neon Apiary", "High above a polluted industrial skyline, a stubborn grandmother tends genetically adapted rooftop beehives producing electric-blue urban honey.", "Eco Drama", 2024, 7.6),
        ("Clockmaker's Dog", "Told entirely from a stray terrier's perspective, a wandering mutt pieces together neighborhood secrets by sniffing lost pocket watches left in repair shops.", "Animation", 2017, 7.9),
        ("Karaoke Exorcist", "A weary Osaka wedding singer discovers off-key eighties power ballads expel mischievous apartment poltergeists refusing to vacate condemned karaoke lounges.", "Horror Comedy", 2022, 7.3),
        ("Desert Icebreaker", "Two rival engineers tow a stranded Arctic research hull across scorching salt flats for an eccentric billionaire's desert sculpture pavilion.", "Absurdist Drama", 2019, 7.2),
        ("Velodrome Ghost", "In 1958 Milan, a deaf track cyclist calibrates drafting speeds by feeling wooden track vibrations as she challenges a corrupt federation.", "Sports Biopic", 2021, 8.0),
        ("Library of Errors", "A junior cataloguer discovers an illicit basement archive storing misprinted novels whose typos miraculously alter local weather forecasts.", "Magical Realism", 2024, 7.8),
        ("Pigeon Dispatch", "During a telecom blackout in Lisbon, neighborhood retirees revive rooftop homing-pigeon networks to pass secret recipes and urgent hospital alerts.", "Comedy Drama", 2020, 7.5),
        ("Ceramic Siege", "Master potters in a quiet valley weaponize razor-thin porcelain acoustics to outwit a reckless mining consortium blasting beside their kilns.", "Satire Drama", 2023, 7.4),
        ("Astral Laundromat", "A twenty-four-hour coin laundry opens a miniature wormhole exclusively on spin cycles, returning mismatched socks inscribed with advice from parallel selves.", "Sci-Fi Comedy", 2025, 7.7),
        ("Tundra Barber", "A flamboyant traveling hairstylist drives a converted school bus across remote Siberian villages, turning dreary winter haircuts into confessions and cabaret.", "Road Documentary", 2018, 7.9),
    ]
    for o in outlier_specs:
        add_row(*o)

    return rows


def _generate_leetcode(seed: int = 101) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    used_titles: set[str] = set()
    rows: List[Dict[str, object]] = []
    idx = 1

    def add_row(title: str, desc: str, difficulty: str, topic: str, acc: float) -> None:
        nonlocal idx
        used_titles.add(title)
        rows.append(
            {
                "id": f"lc_{idx:04d}",
                "title": title,
                "description": desc,
                "difficulty": difficulty,
                "topic": topic,
                "acceptance_rate": round(acc, 1),
            }
        )
        idx += 1

    # Hand-crafted semantic anchors (including DP + shortest path hybrids!)
    anchors = [
        ("Minimum Cost Path with Dynamic Programming", "Given a weighted directed graph and a step budget K, use dynamic programming over state (node, steps) to compute the shortest path cost from source to target. Handle negative cycle checks and memoize transition relaxations efficiently across dense edges.", "Hard", "DP & Graphs", 31.4),
        ("Shortest Path in DAG via Topological DP", "Find the minimum-weight shortest path between source and destination vertices in a directed acyclic graph by ordering nodes topologically and relaxing dynamic programming distance states in O(V + E) time without priority queue overhead.", "Medium", "DP & Graphs", 48.2),
        ("Cheapest Multi-Stop Flight Route", "Given directed flight edges with ticket prices and at most K intermediate layovers, compute the shortest path total fare using Bellman-Ford layered dynamic programming arrays avoiding cycles and exceeding stop limits.", "Medium", "DP & Graphs", 39.6),
        ("Constrained Energy Shortest Path", "Navigate a weighted road network where each edge consumes both travel time and battery energy. Apply multi-dimensional dynamic programming with Dijkstra relaxation to find the minimum-time shortest path staying within battery capacity.", "Hard", "DP & Graphs", 28.9),
        ("Coin Change Minimum Denominations", "Compute the fewest coins required to assemble a target monetary amount from unlimited denomination types using bottom-up unbounded knapsack dynamic programming arrays.", "Medium", "Dynamic Programming", 44.5),
        ("Dijkstra Network Delay Broadcast", "Calculate how long it takes a signal emitted from node K to reach every vertex in a positively weighted directed network using Dijkstra's greedy min-heap shortest path relaxation.", "Medium", "Shortest Path", 54.1),
        ("Longest Substring Without Repeats", "Slide a variable-length two-pointer window across an input string while tracking last-seen character offsets inside a hash map to report the longest duplicate-free contiguous substring in linear time.", "Medium", "Sliding Window", 35.8),
        ("Serialize and Deserialize Binary Tree", "Convert a hierarchical binary tree structure into a compact level-order or preorder string encoding and reconstruct identical parent-child pointer links faithfully with recursive DFS or BFS.", "Hard", "Trees", 57.3),
        ("Largest Rectangle in Histogram", "Maintain an increasing monotonic stack of bar indices across a histogram height array to determine exact left and right expansion boundaries and compute maximum rectangular area in O(N) time.", "Hard", "Monotonic Stack", 45.2),
        ("Word Search with Trie Pruning", "Index a dictionary of target words into a prefix trie and run backtracking depth-first traversal across a 2D character grid, pruning dead branches early to collect every matching word.", "Hard", "Tries", 36.9),
        ("N-Queens Backtracking Board", "Place N chess queens onto an N by N chessboard so no two threaten each other across rows, columns, or diagonals using recursive backtracking with bitmask conflict pruning.", "Hard", "Backtracking", 68.4),
        ("Kruskal Minimum Spanning Cable Network", "Connect all office buildings at minimum total fiber trenching cost by sorting candidate edges by weight and merging disjoint components using union-find with path compression.", "Medium", "Union-Find", 52.7),
    ]
    for a in anchors:
        add_row(*a)

    themes = [
        {
            "topic": "Dynamic Programming",
            "t1": ["Optimal", "Bounded", "Partition", "Circular", "Alternating", "Minimum", "Maximum", "Weighted", "Decode", "Grid"],
            "t2": ["Knapsack", "Subsequence", "Jump Cost", "Robber", "Tiling", "Coin Split", "Edit Distance", "Staircase", "Matrix Chain", "Palette"],
            "setup": ["Given an array of item values and weight capacities,", "Given two nucleotide strings of lengths M and N,", "Given an integer sequence representing daily stock transitions,", "Given a ribbon of length N and allowed cut sizes,", "Given an M by N grid containing positive penalty weights,"],
            "task": ["compute the maximum achievable score subject to budget constraints", "minimize the total insertion, deletion, and substitution operations", "count distinct valid ways to partition elements into balanced groups", "find the longest strictly increasing subsequence ending at each index", "determine the smallest cumulative cost reaching the final state"],
            "technique": ["Formulate overlapping subproblem recurrence relations using 1D/2D dynamic programming tables.", "Compress rolling row memoization states from quadratic to linear auxiliary memory.", "Track include-versus-exclude transition choices across bottom-up DP iterations.", "Handle base cases cleanly while pruning unreachable dp[i][j] states early."],
            "diffs": ["Medium", "Hard"],
            "acc": (26.0, 56.0),
            "target": 55,
        },
        {
            "topic": "Shortest Path",
            "t1": ["Weighted", "Sparse", "Bidirectional", "Delayed", "Relay", "Toll", "Metro", "Signal", "Maritime", "Corridor"],
            "t2": ["Dijkstra", "Shortest Path", "Graph Route", "Bellman Transit", "Floyd Matrix", "BFS Hop", "Zero-One Walk", "A-Star Grid", "Reachability", "Latency"],
            "setup": ["Given a directed weighted adjacency graph of V vertices and E edges,", "Given an undirected road network with edge travel durations and tolls,", "Given a 0-1 binary maze matrix where certain cells cost zero effort,", "Given a list of pairwise server ping latencies and a hub node,", "Given airline corridors containing possible rebate negative edges,"],
            "task": ["find the minimum-weight shortest path distance from source S to target T", "compute all-pairs shortest distances and identify the central hub vertex", "detect negative-weight cycles while relaxing directed graph edges", "calculate the earliest arrival timestamp when nodes open periodically", "return the second-strictly-shortest valid path between endpoints"],
            "technique": ["Use Dijkstra's min-priority queue skipping stale heap entries during edge relaxation.", "Apply Bellman-Ford passes or 0-1 double-ended queue BFS for unit weights.", "Reconstruct optimal predecessor pointers along the shortest path tree cleanly.", "Maintain distance arrays initialized to infinity and validate disconnected targets."],
            "diffs": ["Medium", "Hard"],
            "acc": (28.0, 61.0),
            "target": 53,
        },
        {
            "topic": "Trees",
            "t1": ["Balanced", "Threaded", "Mirrored", "Pruned", "Vertical", "Diameter", "Boundary", "Zigzag", "Ancestor", "Subtree"],
            "t2": ["Binary Tree", "BST Lookup", "AVL Check", "Tree Path", "Level View", "Inorder Split", "Leaf Sum", "Trie Node", "LCA Query", "Tree Codec"],
            "setup": ["Given the root pointer of a binary search tree with unique keys,", "Given a general rooted binary tree containing positive and negative node values,", "Given preorder and inorder traversal arrays representing one tree,", "Given two target node references inside a sprawling hierarchy,", "Given a stream of tree insertions requiring balanced height checks,"],
            "task": ["locate the lowest common ancestor of both queried nodes", "compute the maximum path sum passing through any internal node", "validate strict BST ordering bounds across every subtree branch", "return level-order zigzag node groupings from root down to leaves", "find the longest edge-count diameter spanning two distant leaves"],
            "technique": ["Propagate bottom-up subtree height and aggregate values via recursive DFS.", "Apply iterative Morris or explicit-stack inorder traversal saving heap space.", "Maintain strict (low, high) open interval bounds when validating BST nodes.", "Serialize null markers explicitly for lossless binary tree reconstruction."],
            "diffs": ["Easy", "Medium", "Hard"],
            "acc": (38.0, 74.0),
            "target": 53,
        },
        {
            "topic": "Sliding Window",
            "t1": ["Shortest", "Longest", "Balanced", "Compact", "Minimum", "Bounded", "Exact-K", "Rolling", "Windowed", "Contiguous"],
            "t2": ["Substring", "Subarray", "Window Sum", "Anagram Span", "Median Frame", "Char Cover", "Vowel Slice", "Zero Flip", "Frequency", "Range"],
            "setup": ["Given a sorted integer array and a target sum,", "Given a source string S and a multiset pattern T,", "Given a binary telemetry array allowing at most K bit flips,", "Given a stream of uppercase letters with replacement budget K,", "Given daily temperature readings and fixed window width W,"],
            "task": ["find the shortest contiguous subarray covering every required character", "maximize window length containing at most two distinct element types", "count subarrays whose exact sum stays strictly below threshold T", "locate every starting index forming a valid anagram permutation", "compute the largest monotonic span with bounded max-minus-min spread"],
            "technique": ["Expand the right pointer greedily and shrink left when window invariants break.", "Track active character frequencies in a compact 26-slot array or hash map.", "Converge opposing two pointers inward from sorted array endpoints.", "Convert exact-K subarray counts into atMost(K) minus atMost(K - 1)."],
            "diffs": ["Easy", "Medium"],
            "acc": (34.0, 68.0),
            "target": 53,
        },
        {
            "topic": "Monotonic Stack",
            "t1": ["Next", "Prev", "Bounded", "Sliding", "Skyline", "Trapped", "Stock", "Greedy", "Buffered", "Median"],
            "t2": ["Greater", "Span Stack", "Min Heap", "Task Queue", "K-Closest", "Histogram", "Water Basin", "Scheduler", "Top-K", "Priority"],
            "setup": ["Given an array of bar elevations representing a city skyline,", "Given a live stream of numeric measurements arriving one by one,", "Given CPU task cooldown intervals and task frequency counts,", "Given M sorted linked lists needing continuous k-way merge,", "Given circular daily temperatures across a monitoring loop,"],
            "task": ["compute trapped rainwater units between tallest bounding walls", "report the distance until a strictly warmer day appears", "extract the top K most frequent symbols in better than O(N log N) time", "maintain a real-time running median across incoming stream items", "identify the lexicographically smallest subsequence dropping K digits"],
            "technique": ["Maintain a strictly monotonic stack storing indices for O(N) span bounds.", "Balance dual max-heap and min-heap halves to serve median queries in O(1).", "Process circular arrays virtually via double-length index modulo traversal.", "Evict expired front elements from a monotonic deque inside fixed windows."],
            "diffs": ["Medium", "Hard"],
            "acc": (33.0, 66.0),
            "target": 53,
        },
        {
            "topic": "Tries",
            "t1": ["Prefix", "Suffix", "Wildcard", "Rolling", "Fuzzy", "Compact", "Palindromic", "Bitwise", "Lexical", "Indexed"],
            "t2": ["Trie", "Autocomplete", "Dictionary", "KMP Match", "Hash Search", "Word Filter", "XOR Tree", "Pattern", "Prefix Sum", "Matcher"],
            "setup": ["Given a vocabulary of lowercase words and live keystroke queries,", "Given a long genome text and multiple pattern queries with wildcards,", "Given pairs of words that may concatenate into complete palindromes,", "Given a collection of non-negative integers seeking maximum pairwise XOR,", "Given a file path directory requiring fast longest-prefix routing,"],
            "task": ["return the top three lexicographical autocomplete suggestions per keystroke", "match dot-wildcard regular patterns traversing branching trie nodes", "replace sentence words with their shortest matching root prefix", "find all exact pattern occurrences in linear time using prefix tables", "compute maximum bitwise XOR by branching greedily on opposite bits"],
            "technique": ["Build a 26-branch trie marking terminal word flags and cached frequencies.", "Precompute KMP longest-proper-prefix-suffix failure arrays avoiding backtracking.", "Apply Rabin-Karp rolling polynomial hashing modulo a large prime.", "Combine prefix and reversed suffix tries for bidirectional word queries."],
            "diffs": ["Medium", "Hard"],
            "acc": (31.0, 62.0),
            "target": 53,
        },
        {
            "topic": "Backtracking",
            "t1": ["Distinct", "Unique", "Unique-Path", "Balanced", "Valid", "Partitioned", "Permuted", "Sudoku", "Subset", "Combinatorial"],
            "t2": ["Permutations", "Combinations", "Subsets", "Parentheses", "Solver", "Word Split", "IP Restore", "Queen Layout", "K-Groups", "Tiling"],
            "setup": ["Given an array of integers that may contain duplicate values,", "Given an incomplete 9x9 Sudoku constraint grid with fixed clues,", "Given a string of raw digits awaiting valid IPv4 octet segmentation,", "Given a target sum and reusable positive candidate numbers,", "Given a 2D letter board requiring contiguous non-repeating walks,"],
            "task": ["enumerate all unique subsets without generating duplicate tuples", "generate every balanced string containing N pairs of parentheses", "partition elements into K equal-sum disjoint buckets exhaustively", "search valid chess placements eliminating row, column, and diagonal attacks", "restore every valid dot-separated IP address obeying range rules"],
            "technique": ["Follow choose-explore-unchoose recursion while popping path buffers cleanly.", "Sort input upfront and skip sibling duplicates when i > start.", "Prune infeasible branches immediately using remaining suffix sums and bitmasks.", "Memoize visited failure states when backtracking overlaps with search."],
            "diffs": ["Medium", "Hard"],
            "acc": (41.0, 72.0),
            "target": 53,
        },
        {
            "topic": "Union-Find",
            "t1": ["Connected", "Disjoint", "Redundant", "Dynamic", "Weighted", "Island", "Account", "Cluster", "Bridge", "Spanning"],
            "t2": ["Components", "Union-Find", "Cycle Edge", "Spanning Tree", "Merge Set", "Graph Join", "Equivalence", "Connectivity", "Kruskal", "Network"],
            "setup": ["Given N computers connected by initial fiber links and repair edges,", "Given email-owner records sharing overlapping addresses across accounts,", "Given a stream of land cells appearing gradually across an ocean grid,", "Given equality and inequality variable equations such as a==b and b!=c,", "Given an undirected graph formed by adding one redundant cycle edge,"],
            "task": ["identify the exact extra edge introducing a loop into the tree", "merge overlapping user identities into sorted canonical account groups", "count live island clusters after every sequential water-to-land flip", "determine whether all symbolic equality constraints are mutually satisfiable", "compute the minimum spanning tree connecting every isolated region"],
            "technique": ["Implement disjoint-set union with both path compression and union by rank.", "Sort candidate edges ascending for Kruskal's greedy MST construction.", "Verify cycle closure whenever find(u) equals find(v) prior to merging.", "Maintain component size arrays to answer largest-cluster queries in near O(1)."],
            "diffs": ["Medium", "Hard"],
            "acc": (39.0, 69.0),
            "target": 53,
        },
        {
            "topic": "Bit Manipulation",
            "t1": ["Parity", "Missing", "Single", "Modular", "Prime", "Gray", "Hamming", "XOR", "Power-of-Two", "Bitmask"],
            "t2": ["Mask", "Sieve", "Exponent", "Bit Count", "XOR Pair", "GCD Fold", "Divisor", "Bit Swap", "Code", "Register"],
            "setup": ["Given a large array where every value appears three times except one,", "Given a range [L, R] of 32-bit unsigned integers,", "Given two integers requiring division without multiply or divide operators,", "Given an integer N asking for all primes strictly smaller than N,", "Given a 32-bit unsigned telemetry register needing reversed bit order,"],
            "task": ["isolate the unique element in O(1) extra space using bitwise counters", "compute the bitwise AND across every integer spanning the closed interval", "count total set 1-bits for every number from 0 through N in linear time", "generate an N-bit Gray code sequence flipping exactly one bit per step", "calculate modular exponentiation efficiently under modulo 10^9 + 7"],
            "technique": ["Exploit XOR self-cancellation (x ^ x == 0) and lowest-set-bit tricks (x & -x).", "Clear trailing bits via Brian Kernighan's n & (n - 1) iteration.", "Use fast binary exponentiation squaring base bits in O(log E) steps.", "Apply the Sieve of Eratosthenes marking composite multiples from p*p onward."],
            "diffs": ["Easy", "Medium"],
            "acc": (42.0, 78.0),
            "target": 52,
        },
    ]

    for th in themes:
        for _ in range(th["target"]):
            title = _make_unique_title(rng, th["t2"], used_titles, th["t1"], th["t2"])
            desc = (
                f"{rng.choice(th['setup'])} {rng.choice(th['task'])}. "
                f"{rng.choice(th['technique'])}"
            )
            add_row(
                title,
                desc,
                rng.choice(th["diffs"]),
                th["topic"],
                rng.uniform(*th["acc"]),
            )

    # Outlier / cross-paradigm problems (20)
    outliers = [
        ("LRU Eviction Cache Design", "Design a fixed-capacity key-value cache supporting O(1) get and put operations by pairing a hash table with a doubly linked list tracking recency order.", "Medium", "Design", 43.2),
        ("LFU Frequency Bucket Cache", "Implement a least-frequently-used cache breaking ties by oldest recency using doubly linked frequency buckets indexed by hash maps in constant amortized time.", "Hard", "Design", 44.1),
        ("Twitter Timeline Feed Fanout", "Design an in-memory social timeline supporting post, follow, unfollow, and retrieving the 10 most recent tweets across followees using a k-way min-heap merge.", "Medium", "Design", 39.8),
        ("Random Pointer List Clone", "Deep-copy a linked list where each node holds both next and arbitrary random pointers using O(1) interleaved node weaving without auxiliary hash tables.", "Medium", "Linked List", 58.1),
        ("Spiral Matrix Boundary Walk", "Traverse an M by N rectangular matrix clockwise from outer perimeter inward, shrinking top, bottom, left, and right boundary markers after each sweep.", "Medium", "Matrix", 50.6),
        ("Rotate Image In-Place", "Rotate an N by N pixel grid ninety degrees clockwise in-place by transposing rows with columns across the main diagonal and reversing every row.", "Medium", "Matrix", 75.4),
        ("Game of Life Bit-State Update", "Simulate Conway's cellular automaton in-place inside a 2D board by encoding next-generation alive flags inside unused high bits of each integer cell.", "Medium", "Matrix", 69.7),
        ("Merge Overlapping Intervals", "Given unsorted meeting time spans, sort intervals by start timestamp and coalesce adjacent overlapping segments into minimal disjoint coverage windows.", "Medium", "Intervals", 47.9),
        ("Convex Hull Fence Perimeter", "Given 2D orchard coordinates, compute the tightest bounding convex polygon perimeter enveloping every tree using Andrew's monotone chain cross-product sort.", "Hard", "Geometry", 51.3),
        ("Max Collinear Points on Line", "Determine the maximum number of planar points falling on one exact straight line by hashing reduced gcd slope fractions relative to each anchor point.", "Hard", "Geometry", 26.8),
        ("Reservoir Sampling Stream", "Pick a uniformly random node from an unknown-length singly linked stream in a single linear pass using Knuth's shrinking swap probability formula.", "Medium", "Probability", 62.9),
        ("Weighted Random Index Picker", "Sample array indices strictly proportional to positive integer weights by storing cumulative prefix sums and running binary search over random draws.", "Medium", "Probability", 47.2),
        ("Josephus Elimination Circle", "Given N players standing in a ring removing every K-th participant sequentially, compute the lone survivor position using the modular recurrence relation.", "Medium", "Simulation", 54.6),
        ("Roman Numeral Parser", "Convert canonical Roman numeral strings containing subtractive pairs like IV and CM into exact base-10 integers during a single left-to-right pass.", "Easy", "Parsing", 62.1),
        ("Basic Arithmetic Expression Parser", "Evaluate infix strings with nested parentheses, spaces, addition, subtraction, multiplication, and integer division using an operator precedence stack.", "Hard", "Parsing", 44.3),
        ("Snapshot Versioned Array", "Implement an array supporting set, snap, and historical get(index, snap_id) queries via per-index sparse revision lists and binary search lookups.", "Medium", "Design", 36.7),
        ("Rate Limiter Sliding Log", "Enforce per-client API request quotas over rolling millisecond windows using compact circular timestamps or token-bucket refill arithmetic.", "Medium", "Design", 48.5),
        ("Excel Formula Cell Evaluator", "Support setting numeric cells or sum range formulas on a spreadsheet matrix while propagating updates cleanly through dependency topological order.", "Hard", "Design", 42.6),
        ("Consistent Hash Ring Router", "Distribute storage keys across dynamically added and removed cache shards using virtual replica positions on a sorted circular hash ring.", "Medium", "Design", 46.9),
        ("Text Justification Formatter", "Pack word tokens greedily into fixed-width lines distributing residual space evenly across interior gaps while keeping the final line left-aligned.", "Hard", "Simulation", 45.0),
    ]
    for o in outliers:
        add_row(*o)

    return rows


def _generate_anime(seed: int = 202) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    used_titles: set[str] = set()
    rows: List[Dict[str, object]] = []
    idx = 1

    def add_row(title: str, desc: str, genre: str, year: int, score: float) -> None:
        nonlocal idx
        used_titles.add(title)
        rows.append(
            {
                "id": f"ani_{idx:04d}",
                "title": title,
                "description": desc,
                "genre": genre,
                "year": year,
                "score": round(score, 1),
            }
        )
        idx += 1

    anchors = [
        ("Chronicle of the Pale Notebook", "A razor-sharp high-school prodigy inherits a supernatural ledger bound by grim shinigami rules. While a nocturnal eccentric detective closes in through televised mind-games and deductive traps, the two wage an escalating psychological cat-and-mouse war across Tokyo.", "Psychological Mystery", 2006, 8.9),
        ("Orbital Frame Valkyrie", "Civilian colony refugees pilot aging twin-reactor mecha suits through shattered Lagrange debris fields to repel an imperial armada. Caught between pacifist diplomacy and brutal mobile-suit duels, reluctant teenage aces question the propaganda fueling endless orbital warfare.", "Mecha", 2019, 8.4),
        ("Microwave Paradox", "An eccentric Akihabara lab tinkerer accidentally discovers a makeshift microwave that routes short text messages backward into yesterday. Every altered timeline ripples with terrifying butterfly consequences as he leaps repeatedly to save his closest friend.", "Time-Travel Sci-Fi", 2011, 9.0),
        ("Iron Fist Tournament Arc", "An underdog dojo apprentice lacking innate spirit energy trains under a banished grandmaster to enter the grand martial-arts elimination bracket. Against rivals wielding lightning palms and gravity kicks, pure grit and tactical counters ignite arena rivalries.", "Shonen Action", 2020, 8.5),
        ("Crimson Alchemist Brothers", "Two orphaned brothers scarred by a forbidden resurrection ritual travel across war-torn provinces searching for a mythic philosopher's relic. Confronting state military conspiracies and immortal homunculi, they learn every transmutation demands equal human sacrifice.", "Dark Fantasy", 2009, 9.1),
        ("Court of Rising Spikes", "A short but fiercely leaping setter joins a faded prefectural volleyball squad determined to reclaim the national spring tournament berth. Through grueling summer training camps, precision quick-attacks, and stubborn team chemistry, they battle powerhouse rivals point by point.", "Sports", 2014, 8.7),
        ("Matcha Afternoon Club", "Four quiet classmates restore an overgrown lakeside tea pavilion after school, sharing homemade wagashi, acoustic guitar chords, and unhurried rainy afternoons. Gentle humor and watercolor seasons celebrate tiny everyday joys far away from urban rush.", "Slice of Life", 2021, 8.2),
        ("Cobalt Proxy", "In a rain-drenched dystopian dome where memory chips are bought in neon alleys, a cyborg bounty hunter pursues a rogue hacker erasing citizen identities. Philosophy and jazz-soaked gunfights collide beneath flickering corporate holograms.", "Cyberpunk", 2018, 8.6),
        ("Ledger of the Frontier Guild", "Reincarnated into a neglected snowbound barony with only civil-engineering memories, a pragmatic strategist reforms arcane irrigation, alchemy taxes, and academy exams. Outsmarting corrupt dukes and dungeon syndicates, he quietly raises a thriving frontier kingdom.", "Isekai", 2022, 8.3),
    ]
    for a in anchors:
        add_row(*a)

    themes = [
        {
            "genre": "Mecha",
            "t1": ["Orbital", "Valkyrie", "Aegis", "Cobalt", "Solar", "Zero-G", "Titan", "Starframe", "Iron", "Lagrange"],
            "t2": ["Gundam", "Frame", "Cavalry", "Unit", "Armada", "Wing", "Cockpit", "Colony", "Vanguard", "Lancer"],
            "lead": ["a reluctant colony maintenance teen", "a scarred veteran test pilot", "a tactical carrier commander", "a rebellious cadet defector", "a synthetic neural-link ace"],
            "setting": ["aboard spinning cylindrical space colonies besieged by orbital drop pods", "across scarred lunar craters shrouded in anti-radar chaff clouds", "inside experimental bipedal frames synced directly to pilot adrenaline", "along contested asteroid mining corridors choked with drifting hull wreckage"],
            "plot": ["masters unpredictable high-G thrusters against ruthless imperial ace squadrons", "confronts civilian casualties hidden behind sanitized fleet propaganda broadcasts", "forges shaky battlefield truces with rival mercenaries piloting relic chassis", "defends evacuation shuttles as reactor coolant needles climb past redline"],
            "tone": ["blending crisp mechanical combat with poignant anti-war drama.", "driven by gleaming cockpit telemetry, heartbreak, and orchestral tension.", "examining the steep emotional toll paid by young pilots built for peace."],
            "years": (1985, 2025),
            "scores": (7.1, 8.8),
            "target": 55,
        },
        {
            "genre": "Psychological Mystery",
            "t1": ["Silent", "Crimson", "Phantom", "Hollow", "Black", "Mirror", "Whisper", "Locked", "Pale", "Midnight"],
            "t2": ["Verdict", "Detective", "Archive", "Ledger", "Covenant", "Mask", "Puzzle", "Specter", "Parlor", "Cipher"],
            "lead": ["an eccentric insomniac sleuth", "a calculating student council strategist", "a medium who hears residual death echoes", "a disgraced forensic profiler", "an aloof occult bookstore owner"],
            "setting": ["inside rain-soaked Tokyo districts haunted by impossible locked-room murders", "around an elite boarding school governed by secret psychological wagers", "across eerie shrine villages where supernatural folklore rules midnight curfews", "through tangled underground gambling halls run by masked syndicate brokers"],
            "plot": ["engages in ruthless cat-and-mouse mind games against an unseen serial mastermind", "exposes deceptive alibis forged by hypnotic curses and unreliable witnesses", "pieces together cryptic suicide notes masking a decade-old institutional cover-up", "races shifting suspicion where allies weaponize secrets to survive elimination"],
            "tone": ["crackling with razor-sharp deduction, eerie dread, and moral ambiguity.", "delivering slow-burn supernatural suspense and intoxicating intellect duels.", "twisting truth and paranoia until the final courtroom-style reveal."],
            "years": (1998, 2025),
            "scores": (7.4, 9.0),
            "target": 55,
        },
        {
            "genre": "Time-Travel Sci-Fi",
            "t1": ["Quantum", "Chrono", "Astral", "Looping", "Glass", "Amber", "Echo", "Divergent", "Stellar", "Second"],
            "t2": ["Clock", "Gate", "Summer", "Signal", "Timeline", "Train", "Diary", "Meridian", "Shift", "Memory"],
            "lead": ["a clumsy amateur radio tinkerer", "a grieving high-school track sprinter", "a lonely observatory intern", "a time-displaced manga editor", "a quiet acoustic engineer"],
            "setting": ["between humid Akihabara alleys and blinking experimental microwave labs", "on an island town resetting every festival fireworks finale at dusk", "inside a subterranean physics vault tracking hairline worldline divergence", "along a seaside commuter line crossing mysteriously vanished decades"],
            "plot": ["sends desperate warnings backward trying to undo a friend's tragic accident", "navigates agonizing butterfly effects erasing cherished relationships overnight", "decodes overlapping memories leaking across splintered parallel timelines", "sacrifices personal happiness to steer the worldline toward a fragile dawn"],
            "tone": ["balancing clever quantum paradoxes with devastating emotional stakes.", "glowing with summer nostalgia, bittersweet sacrifice, and sci-fi mystery.", "turning fleeting afternoons into urgent battles against entropy."],
            "years": (2006, 2025),
            "scores": (7.3, 9.1),
            "target": 55,
        },
        {
            "genre": "Shonen Action",
            "t1": ["Blazing", "Tempest", "Thunder", "Crimson", "Roaring", "Rising", "Storm", "Iron", "Solar", "Azure"],
            "t2": ["Fist", "Breaker", "Arena", "Vanguard", "Spiral", "Blade", "Brawler", "Striker", "Tournament", "Soul"],
            "lead": ["a boisterous village orphan", "a reckless martial-arts prodigy", "a quiet gravity-wielding underdog", "a determined apprentice swordsman", "a scarred bare-knuckle contender"],
            "setting": ["inside roaring stadium brackets packed with flamboyant rival schools", "across floating training peaks watched by demanding eccentric masters", "through underground elimination arenas celebrating kinetic hand-to-hand mastery", "along dusty festival towns testing elemental aura disciplines"],
            "plot": ["pushes past bruised ribs to unlock a signature counter-strike technique", "earns respect from arrogant prodigies through fierce stubborn determination", "unravels the corrupt syndicate rigging national martial-arts championships", "stands shoulder to shoulder with loyal teammates against impossible odds"],
            "tone": ["exploding with fluid sakuga choreography, hot-blooded spirit, and camaraderie.", "delivering electrifying tournament hype and hard-earned athletic growth.", "firing pure adrenaline from opening bell straight to the final clash."],
            "years": (1999, 2025),
            "scores": (7.2, 8.9),
            "target": 55,
        },
        {
            "genre": "Dark Fantasy",
            "t1": ["Ashen", "Blood", "Obsidian", "Cursed", "Eclipse", "Shattered", "Thorn", "Demon", "Hex", "Moonlit"],
            "t2": ["Slayer", "Alchemy", "Coven", "Grimoire", "Requiem", "Abyss", "Order", "Pact", "Blight", "Lament"],
            "lead": ["a sworn demon-hunting swordsman", "a taboo-scarred royal alchemist", "a cursed nun wielding silver chains", "a half-spirit mercenary outcast", "a grieving apothecary hunter"],
            "setting": ["through fog-choked gothic cathedrals plagued by nocturnal blood curses", "across ash-swept borderlands scarred by forbidden alchemical war crimes", "inside decaying walled kingdoms ruled by immortal grotesque aristocrats", "beneath blood-red eclipses where ancient seals crack open in silence"],
            "plot": ["hunts tragic monsters born from human greed, grief, and broken vows", "exposes high-ranking inquisitors harvesting souls to fuel secret rituals", "pays steep physical prices whenever taboo transmutation circles ignite", "clings to fleeting compassion amid relentless cruelty and despair"],
            "tone": ["rendered in stark gothic shadows, haunting strings, and visceral swordplay.", "exploring moral decay and stubborn hope inside unforgiving worlds.", "melding tragic monster folklore with blistering kinetic combat."],
            "years": (1997, 2025),
            "scores": (7.3, 9.1),
            "target": 55,
        },
        {
            "genre": "Sports",
            "t1": ["Golden", "Ace", "Full-Court", "Fast-Break", "Sprint", "Relay", "Diamond", "Blue", "Peak", "Final"],
            "t2": ["Serve", "Inning", "Whistle", "Spike", "Lap", "Drive", "Pitch", "Match", "Court", "Goal"],
            "lead": ["an explosive undersized spiker", "a sharp-eyed rookie catcher", "a stubborn comeback marathoner", "a quiet tactical basketball guard", "a fierce junior-high cyclist"],
            "setting": ["inside squeaking high-school gymnasiums preparing for nationals", "across sunlit prefectural baseball stadiums drenched in cicada chorus", "along brutal mountain climb stages testing lung capacity and grit", "within crowded swimming pools where hundredths of a second decide destiny"],
            "plot": ["perfects risky signature teamwork plays through relentless dawn drills", "clashes respectfully against intimidating undefeated powerhouse captains", "overcomes injury doubts and bitter semi-final losses alongside seniors", "turns a ragtag underfunded club into genuine championship contenders"],
            "tone": ["brimming with electric rally tension, sweat, and heartfelt locker-room bonds.", "capturing raw athletic discipline and ecstatic buzzer-beating joy.", "turning every timeout and deep breath into gripping theatrical drama."],
            "years": (2004, 2025),
            "scores": (7.2, 8.9),
            "target": 54,
        },
        {
            "genre": "Slice of Life",
            "t1": ["Warm", "Cedar", "Rainy", "Coastal", "Clover", "Matcha", "Morning", "Quiet", "Breeze", "Sunlit"],
            "t2": ["Bakery", "Bicycle", "Station", "Porch", "Notebook", "Tea Club", "Hillside", "Garden", "Cafe", "Window"],
            "lead": ["a burned-out city illustrator", "three cheerful rural schoolgirls", "a gentle mountain postman", "a shy ceramic apprentice", "an optimistic neighborhood baker"],
            "setting": ["in a sleepy cedar-scented seaside town facing tranquil bamboo hills", "inside a sunlit wooden tea room overlooking misty rice terraces", "around cozy weekend campsites warmed by crackling charcoal lanterns", "along quiet riverbanks lined with cherry blossoms and drifting clouds"],
            "plot": ["savors seasonal stews, gentle neighborhood errands, and unhurried talks", "helps shy newcomers discover small hobbies and easy laughter", "celebrates handwritten postcards, rainy-day naps, and glowing fireflies", "slowly mends quiet loneliness through soft everyday kindness"],
            "tone": ["offering restorative iyashikei calm wrapped in lush painterly backdrops.", "glowing with soothing acoustics, gentle comedy, and tender nostalgia.", "making ordinary weekday afternoons feel deeply worth remembering."],
            "years": (2005, 2025),
            "scores": (7.1, 8.7),
            "target": 54,
        },
        {
            "genre": "Cyberpunk",
            "t1": ["Neon", "Static", "Synth", "Chrome", "Binary", "Shadow", "Ghost", "Wire", "Acid", "Electric"],
            "t2": ["Hunter", "District", "Shell", "Run", "Hack", "Rain", "Proxy", "Underworld", "Driver", "Nexus"],
            "lead": ["a cynical cyborg bounty hunter", "an underground acoustic hacker", "a street-smart courier android", "a burned-out corporate net-cop", "a memory-scrubbing street medic"],
            "setting": ["beneath towering holographic skyscrapers drowning in perpetual neon rain", "across cramped underground noodle alleys humming with illegal firmware", "inside orbital slum barges traded between ruthless megacorp syndicates", "through glowing augmented-reality subways haunted by phantom AI viruses"],
            "plot": ["chases rogue sentient routines leaking forbidden corporate secrets", "navigates deadly rooftop gunfights backed by pulsing acid-jazz soundtracks", "confronts forged childhood memories implanted by shadowy security bureaus", "protects fragile analog friendships inside a relentlessly digitized metropolis"],
            "tone": ["dripping with moody rain reflections, kinetic gunplay, and existential bite.", "blending sleek dystopian worldbuilding with razor-edge philosophical dialogue.", "charging every smoky bar scene with cool noir electricity."],
            "years": (1995, 2025),
            "scores": (7.2, 8.9),
            "target": 54,
        },
        {
            "genre": "Isekai",
            "t1": ["Frontier", "Arcane", "Guild", "Royal", "Emerald", "Silver", "Grand", "Merchant", "Runic", "Scholar"],
            "t2": ["Academy", "Kingdom", "Chronicle", "Ledger", "Caravan", "Sanctuary", "Tower", "Banner", "Tome", "Citadel"],
            "lead": ["a pragmatic civil-engineer reincarnate", "a clever logistics accountant", "a humble herbalist summoned sideways", "an undervalued library mage", "a sharp-eyed caravan merchant"],
            "setting": ["across a struggling snowy frontier duchy rich in neglected mana springs", "inside a prestigious magic academy divided by proud noble factions", "along bustling cobblestone trade roads linking beastkin and dwarven guilds", "within a vibrant dungeon-delving capital fueled by crafting licenses"],
            "plot": ["reforms clumsy tax ledgers, clean aqueducts, and guild apprenticeship rules", "invents clever industrial alchemy gadgets outsmarting greedy merchant cartels", "trains overlooked commoner mages into a formidable diplomatic house", "expands peaceful regional alliances while neutralizing scheming royal ministers"],
            "tone": ["combining cozy kingdom-building ingenuity with brisk fantasy politics.", "rewarding smart planning, charming tavern camaraderie, and vibrant magic.", "blending upbeat adventure with satisfying economic problem-solving."],
            "years": (2013, 2025),
            "scores": (6.9, 8.5),
            "target": 54,
        },
    ]

    for th in themes:
        for _ in range(th["target"]):
            title = _make_unique_title(rng, th["t2"], used_titles, th["t1"], th["t2"])
            desc = (
                f"{rng.choice(th['lead']).capitalize()} operates {rng.choice(th['setting'])}. "
                f"Each arc follows how the hero {rng.choice(th['plot'])}, "
                f"{rng.choice(th['tone'])}"
            )
            add_row(
                title,
                desc,
                th["genre"],
                rng.randint(*th["years"]),
                rng.uniform(*th["scores"]),
            )

    # Outliers (20)
    outliers = [
        ("Orchestra of Brass Cats", "Stray alley cats form a midnight jazz ensemble inside an abandoned concert hall while a grumpy night janitor silently transcribes their improvisations.", "Musical Comedy", 2021, 7.9),
        ("Antarctic Mail Runner", "A cheerful postal sled driver delivers overdue handwritten letters across windswept research stations, mediating feuds between eccentric penguin biologists.", "Adventure", 2020, 7.7),
        ("Origami Sushi Chef", "An avant-garde Kyoto chef competes in surreal gastronomy duels folding paper-thin seasonal sashimi sculpted like classical woodblock waves.", "Gourmet Comedy", 2022, 7.5),
        ("Bonsai Space Station", "Retired botanists tend miniature maple forests aboard a quiet greenhouse satellite orbiting Earth, trading poetic haiku across static radio links.", "Sci-Fi Drama", 2023, 8.1),
        ("Kite Courier Guild", "Young wind-riders glide massive bamboo kites across canyon villages carrying fragile glass potions and urgent storm alerts above roaring rapids.", "Steampunk", 2019, 8.0),
        ("Museum of Lost Hats", "A polite ghost curator catalogs centuries of forgotten headwear, reliving bittersweet flashbacks of travelers whenever someone tries one on.", "Fantasy Slice of Life", 2024, 7.8),
        ("Midnight Shogi Club", "Retired taxi drivers gather in a glowing twenty-four-hour diner playing fiercely theatrical shogi games narrated like epic samurai sieges.", "Comedy Drama", 2018, 7.6),
        ("Subway Glassblower", "Below bustling transit escalators, a deaf artisan transforms shattered train glass into luminous chimes echoing rush-hour footsteps.", "Art Drama", 2021, 8.2),
        ("Snail Racing Circuit", "Deadpan countryside grandmothers engineer aerodynamic garden-snail shells for high-stakes rainy-season tournaments with dramatic sports commentary.", "Absurdist Comedy", 2020, 7.3),
        ("Cloud Cartographer", "A fearless zeppelin illustrator charts shifting thunderhead ecosystems inhabited by translucent sky-whales migrating above industrial smog.", "Adventure Fantasy", 2023, 8.4),
        ("Ramen Time Capsule", "A wandering noodle truck appears exclusively during midnight thunderstorms, serving bowls that temporarily restore one cherished forgotten memory.", "Magical Realism", 2022, 8.1),
        ("Clockwork Choir", "Victorian puppeteers build porcelain automatons capable of polyphonic choral hymns, questioning whether devotion requires a beating heart.", "Gothic Drama", 2019, 7.9),
        ("Volcanic Hot Spring Inn", "Exhausted mythical creatures book off-season sulfur baths run by an unflappable human innkeeper enforcing strict no-cursing etiquette.", "Supernatural Comedy", 2021, 7.8),
        ("Paper Plane Olympiad", "A quirky robotics club abandons heavy drones to engineer razor-precise folded paper gliders shattering indoor aerodynamic distance records.", "School Comedy", 2024, 7.5),
        ("Harbor Lighthouse Radio", "During a relentless typhoon, a timid broadcast student plays soothing vinyl ballads for stranded fishing boats waiting out dark swells.", "Drama", 2020, 8.0),
        ("Porcelain Detective Agency", "A talking vintage teacup and an absent-minded antique restorer solve petty heirloom thefts across quiet Kyoto flea markets.", "Cozy Mystery", 2023, 7.6),
        ("Desert Train Orchestra", "Musicians ride a rusty transcontinental sleeper crossing ochre dunes, playing dusk platform concerts to revive fading whistle-stop towns.", "Music Adventure", 2018, 8.2),
        ("Library Dragon Keeper", "A meticulous junior librarian trains a sneezing pygmy dragon tasked with quietly roasting moldy banned pamphlets in the basement.", "Fantasy Comedy", 2022, 7.4),
        ("Neon Laundromat Spirits", "Chubby towel yokai assist tired graveyard-shift nurses inside a humming coin laundry exchanging life advice over warm canned coffee.", "Supernatural Slice of Life", 2024, 7.9),
        ("Astronomer's Cat", "An arrogant calico prowling a hilltop observatory accidentally uncovers an uncatalogued comet while swatting glowing brass lens dials.", "Short Anthology", 2025, 7.7),
    ]
    for o in outliers:
        add_row(*o)

    return rows


def _generate_ai_papers(seed: int = 303) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    used_titles: set[str] = set()
    rows: List[Dict[str, object]] = []
    idx = 1

    def add_row(title: str, desc: str, topic: str, year: int, citations: int) -> None:
        nonlocal idx
        used_titles.add(title)
        rows.append(
            {
                "id": f"pap_{idx:04d}",
                "title": title,
                "description": desc,
                "topic": topic,
                "year": year,
                "citations": citations,
            }
        )
        idx += 1

    anchors = [
        ("Sparse Block Attention at Million-Token Context", "Proposes a hardware-aware sparse block attention kernel reducing quadratic self-attention memory complexity across million-token transformer scaling laws while preserving needle-in-a-haystack recall.", "Transformers & Attention", 2024, 1840),
        ("Consistency Flow Matching for Fast Diffusion", "Distills iterative denoising diffusion trajectories into two-step straight-line velocity flows for photorealistic high-resolution image synthesis on consumer GPUs.", "Diffusion & Generative Vision", 2024, 1420),
        ("Offline Policy Optimization via Advantage Shaping", "Introduces conservative Bellman advantage penalties enabling safe offline reinforcement learning from noisy suboptimal demonstration buffers without simulator queries.", "Reinforcement Learning", 2023, 980),
        ("Heterogeneous Spectral Graph Neural Networks", "Combines adaptive Chebyshev graph convolution filters with multi-relational edge encodings for large-scale molecular property prediction and node classification.", "Graph Neural Networks", 2023, 1120),
        ("Hierarchical Navigable Small World Quantization", "Analyzes diversity-pruned multi-layer HNSW neighbor graphs paired with product quantization to deliver sub-5ms approximate nearest neighbor vector retrieval at high recall.", "Vector Search & Retrieval", 2022, 2650),
        ("Sub-4-Bit Activation-Aware Weight Quantization", "Protects salient outlier weight channels with per-group scaling factors so 70B autoregressive language models fit cleanly inside single-GPU VRAM with minimal perplexity loss.", "Systems & Quantization", 2024, 2110),
        ("Sparse Autoencoder Mechanistic Interpretability", "Decomposes dense residual stream activations inside transformer layers into monosemantic interpretable feature dictionaries for steering safety and refusal circuits.", "Alignment & Interpretability", 2024, 1690),
        ("Unified Vision-Language Token Alignment", "Projects dynamic high-resolution visual patches and interleaved audio spectrograms into a shared contrastive latent space for zero-shot multimodal reasoning.", "Multimodal Foundation Models", 2024, 1930),
        ("Visuomotor Diffusion Policies for Bimanual Grasping", "Conditions closed-loop robotic action chunk trajectories on multi-camera RGB-D streams to perform deformable cloth folding and delicate cable insertion.", "Robotics & Embodied Control", 2024, 1280),
    ]
    for a in anchors:
        add_row(*a)

    themes = [
        {
            "topic": "Transformers & Attention",
            "t1": ["Sparse", "Linear", "Flash", "Rotary", "Gated", "Ring", "Recurrent", "Causal", "Sliding", "Adaptive"],
            "t2": ["Attention", "Transformer", "Context", "RoPE", "KV-Cache", "Token Routing", "Scaling Law", "MoE Layer", "Decoder", "State Space"],
            "method": ["introduces a tiled SRAM-aware attention kernel", "replaces quadratic pairwise softmax logits with linear recurrence", "routes tokens dynamically across sparse mixture-of-experts heads", "extends rotary positional encodings to extrapolated sequence horizons"],
            "focus": ["preserving sharp long-context retrieval across 128K-token benchmarks", "stabilizing gradient norms during deep trillion-token pretraining runs", "halving key-value cache memory footprint during batched decoding", "reducing attention FLOPs while matching dense baseline perplexity"],
            "eval": ["Empirical ablations report strong scaling-law efficiency on language modeling and reasoning suites."],
            "years": (2019, 2025),
            "cites": (120, 4800),
            "target": 55,
        },
        {
            "topic": "Diffusion & Generative Vision",
            "t1": ["Latent", "Flow", "Consistency", "Rectified", "Score", "Cascaded", "Denoising", "Control", "Spectral", "Guided"],
            "t2": ["Diffusion", "Generator", "Flow Match", "Autoencoder", "Sampler", "Synthesis", "Video Model", "NeRF", "Radiance", "Texture"],
            "method": ["formulates rectified ODE probability flow trajectories", "conditions denoising score networks on spatial depth and edge maps", "compresses high-resolution frames into compact perceptual latent grids", "distills fifty-step DDIM sampling down to four deterministic evaluations"],
            "focus": ["eliminating temporal flicker across coherent multi-second video generation", "sharpening fine typography rendering and anatomical hand fidelity", "accelerating image-to-3D Gaussian splat reconstruction under real-time budgets", "balancing classifier-free guidance diversity against prompt alignment"],
            "eval": ["Quantitative evaluations achieve state-of-the-art FID, CLIP-score, and human aesthetic preference."],
            "years": (2020, 2025),
            "cites": (90, 5200),
            "target": 55,
        },
        {
            "topic": "Reinforcement Learning",
            "t1": ["Proximal", "Offline", "Hierarchical", "Model-Based", "Curiosity", "Multi-Agent", "Inverse", "Conservative", "Distributional", "Meta"],
            "t2": ["Policy", "Q-Learning", "Actor-Critic", "World Model", "Reward", "Planning", "Bandit", "Rollout", "Exploration", "Control"],
            "method": ["trains a latent dynamics world model with imagination rollouts", "regularizes actor-critic policy updates via clipped importance ratios", "decomposes sparse-reward horizons using sub-goal option hierarchies", "shapes intrinsic curiosity bonuses from episodic novelty prediction errors"],
            "focus": ["improving sample efficiency in continuous MuJoCo control benchmarks", "preventing distributional Q-value overestimation on offline log datasets", "coordinating decentralized cooperative multi-agent navigation policies", "aligning human preference rankings via direct reward-free optimization"],
            "eval": ["Experiments show lower variance returns and faster asymptotic convergence across stochastic arenas."],
            "years": (2018, 2025),
            "cites": (80, 4100),
            "target": 55,
        },
        {
            "topic": "Graph Neural Networks",
            "t1": ["Equivariant", "Spectral", "Temporal", "Heterogeneous", "Message", "Subgraph", "Sheaf", "Hypergraph", "Geometric", "Relational"],
            "t2": ["Graph Net", "GNN", "Convolution", "Pooling", "Message Pass", "Link Pred", "Molecule", "Topology", "Embedding", "GraphFormer"],
            "method": ["augments neighborhood message passing with SE(3) geometric equivariance", "learns spectral Laplacian positional encodings via sparse eigenmaps", "aggregates dynamic temporal edge interactions using decaying memory queues", "combines higher-order simplicial complexes to overcome oversquashing"],
            "focus": ["accurately forecasting quantum molecular energies and protein binding sites", "detecting coordinated anomaly rings inside massive financial transaction graphs", "predicting missing biomedical knowledge-graph triples inductively", "preventing feature oversmoothing across deep multi-hop graph stacks"],
            "eval": ["Benchmarks validate consistent gains on OGB, QM9, and dynamic citation prediction tasks."],
            "years": (2019, 2025),
            "cites": (70, 3400),
            "target": 55,
        },
        {
            "topic": "Vector Search & Retrieval",
            "t1": ["Quantized", "Navigable", "Disk", "Hybrid", "Filtered", "Late-Interact", "Product", "Residual", "Graph", "Metric"],
            "t2": ["HNSW", "ANN Index", "Retriever", "Embedding", "Codebook", "RAG Pipeline", "Recall", "Bi-Encoder", "Reranker", "Vector Store"],
            "method": ["constructs diversity-pruned hierarchical navigable small world graphs", "combines inverted file partitioning with asymmetric product quantization", "fuses dense bi-encoder cosine rankings with sparse BM25 lexical scores", "applies disk-aligned Vamana graph layouts minimizing random SSD page reads"],
            "focus": ["maintaining >98% Recall@10 under tight sub-10ms tail latency SLAs", "enforcing arbitrary metadata predicate filters without graph disconnection", "compressing 768D float32 corpora by 16x using binary Matryoshka prefixes", "reducing retrieval-augmented hallucination via fine-grained cross-encoders"],
            "eval": ["Profiling on SIFT, MSMARCO, and BEIR confirms superior queries-per-second per gigabyte of RAM."],
            "years": (2019, 2025),
            "cites": (110, 4400),
            "target": 55,
        },
        {
            "topic": "Systems & Quantization",
            "t1": ["INT4", "Speculative", "Paged", "Tensor", "Fused", "Zero-Copy", "Ring-AllReduce", "AWQ", "FP8", "Kernel"],
            "t2": ["Inference", "Quantization", "Compiler", "Scheduler", "Offloading", "Pruning", "Throughput", "Memory", "Batching", "Runtime"],
            "method": ["schedules non-contiguous KV-cache blocks using virtual memory paging", "drafts multi-token speculative bursts verified in parallel by the target model", "fuses RMSNorm, quantization, and GEMV reductions into single CUDA kernels", "applies activation-aware mixed-precision calibration protecting outlier weights"],
            "focus": ["maximizing tokens-per-second throughput under strict GPU HBM bandwidth caps", "eliminating memory fragmentation across variable-length concurrent request batches", "running billion-parameter inference on CPU ONNX and edge laptops", "preserving downstream accuracy after structured 2:4 N:M weight sparsity"],
            "eval": ["Microbenchmarks measure up to 4.2x latency speedups and 3.5x lower peak memory RSS."],
            "years": (2021, 2025),
            "cites": (95, 3900),
            "target": 55,
        },
        {
            "topic": "Alignment & Interpretability",
            "t1": ["Mechanistic", "Constitutional", "Sparse", "Direct", "Causal", "Activation", "Red-Team", "Scalable", "Debate", "Truthful"],
            "t2": ["Alignment", "Autoencoder", "Steering", "Circuit", "Preference", "Safety", "Probe", "Oversight", "Guardrail", "Attribution"],
            "method": ["extracts monosemantic latent dictionaries using L1-regularized sparse autoencoders", "performs causal activation patching to localize factual induction heads", "optimizes human preference policies using direct contrastive likelihood ratios", "applies adversarial red-teaming curricula exposing subtle jailbreak vulnerabilities"],
            "focus": ["preventing sycophancy, deceptive reward hacking, and brittle refusal loops", "tracing exact attention pathways driving multi-hop compositional errors", "measuring calibrated epistemic uncertainty under out-of-distribution shifts", "auditing fine-tuned open weights for unwanted memorization leakage"],
            "eval": ["Human oversight audits verify stronger honesty, robustness, and controllable steering vectors."],
            "years": (2021, 2025),
            "cites": (60, 3200),
            "target": 55,
        },
        {
            "topic": "Multimodal Foundation Models",
            "t1": ["Vision", "Audio", "Omnimodal", "Cross-Modal", "Grounded", "Contrastive", "Any-to-Any", "Spatial", "Document", "Video"],
            "t2": ["Encoder", "Bridge", "VLM", "Alignment", "Captioner", "Grounding", "Tokenizer", "Fusion", "Pretraining", "Adapter"],
            "method": ["aligns image-patch, waveform, and text tokens via symmetric InfoNCE objectives", "interleaves dynamic tiled OCR layouts with autoregressive language decoders", "trains unified discrete VQ audio-visual codebooks for bidirectional generation", "projects frozen vision towers into LLM embeddings through gated cross-attention"],
            "focus": ["answering complex chart, diagram, and dense PDF reasoning questions accurately", "localizing referred objects via bounding-box coordinate token regression", "retaining fine-grained temporal audio events inside hour-long video summaries", "boosting zero-shot transfer across unseen cross-modal retrieval benchmarks"],
            "eval": ["Evaluations show strong gains across VQA, DocVQA, AudioSet, and multimodal grounding suites."],
            "years": (2020, 2025),
            "cites": (105, 5500),
            "target": 54,
        },
        {
            "topic": "Robotics & Embodied Control",
            "t1": ["Bimanual", "Quadruped", "Tactile", "Sim-to-Real", "Affordance", "Visuomotor", "Locomotion", "Grasping", "Mobile", "Dexterous"],
            "t2": ["Manipulation", "Policy", "Controller", "Planner", "End-Effector", "Kinematics", "Teleop", "Navigation", "Arm", "Agent"],
            "method": ["predicts smooth receding-horizon action chunks using conditional diffusion", "transfers randomized physics simulation policies onto agile legged hardware", "fuses optical tactile fingertip slip sensors with wrist-mounted RGB-D cameras", "grounds high-level language instructions into 3D voxel affordance heatmaps"],
            "focus": ["achieving robust millimeter-scale assembly under unpredictable lighting changes", "traversing slick rocky terrain without explicit elevation map construction", "recovering gracefully from mid-grasp object drops and human perturbations", "scaling generalist visuomotor policies across diverse robot embodiments"],
            "eval": ["Real-world tabletop and field trials demonstrate significant task completion rate improvements."],
            "years": (2019, 2025),
            "cites": (65, 2900),
            "target": 54,
        },
    ]

    for th in themes:
        for _ in range(th["target"]):
            title = _make_unique_title(rng, th["t2"], used_titles, th["t1"], th["t2"])
            desc = (
                f"This paper {rng.choice(th['method'])}, "
                f"{rng.choice(th['focus'])}. "
                f"{rng.choice(th['eval'])}"
            )
            add_row(title, desc, th["topic"], rng.randint(*th["years"]), rng.randint(*th["cites"]))

    outliers = [
        ("Acoustic Whale Syntax Discovery", "Self-supervised spectrogram clustering uncovers rhythmic coda dialects across migratory sperm whale pods.", "Bioacoustics", 2024, 340),
        ("Archaeological Scroll CT Unwrapping", "Volumetric X-ray tomography paired with ink-detection CNNs reads carbonized Herculaneum papyrus scrolls virtually.", "Digital Humanities", 2024, 620),
        ("Quantum Error Surface Decoder", "Recurrent neural syndrome decoders suppress logical qubit error rates below threshold on cryogenic superconducting lattices.", "Quantum Computing", 2024, 510),
        ("Exoplanet Atmospheric Retrieval", "Bayesian normalizing flows rapidly infer methane and water abundances from noisy infrared transit spectra.", "Astrophysics", 2023, 290),
        ("Ancient Cuneiform Translation", "Cross-lingual morphological alignment reconstructs damaged Akkadian clay trade tablets for museum archives.", "Computational Linguistics", 2023, 180),
        ("Smart Grid Lightning Forecasting", "Spatiotemporal radar transformers warn regional substations twelve minutes prior to severe geomagnetic surges.", "Climate AI", 2024, 240),
        ("Mycelium Bio-Computing Logic", "Spiking electrical signal experiments model analog reservoir computing across living fungal hyphal networks.", "Biocomputing", 2022, 95),
        ("Automated Proof Formalization", "Monte Carlo tree search synthesizes verified Lean 4 math proofs for competition olympiad geometry lemmas.", "Formal Math", 2024, 480),
        ("Seismic Micro-Tremor Early Warning", "Edge convolutional detectors identify destructive P-wave arrivals inside smartphone accelerometer swarms.", "Geophysics", 2023, 370),
        ("Microfluidics Droplet Routing", "Real-time droplet tracking automates combinatorial chemical synthesis inside programmable lab-on-a-chip arrays.", "Chemistry AI", 2022, 160),
        ("Medieval Music Notation OCR", "Transformer sequence readers transcribe illuminated neume manuscript pages into playable MIDI polyphony.", "Music Tech", 2023, 120),
        ("Solar Flare Plasma Surrogates", "Fourier neural operators simulate magnetohydrodynamic coronal mass ejections orders of magnitude faster.", "Plasma Physics", 2024, 310),
        ("Urban Canopy Heat Mapping", "Satellite thermal fusion predicts block-level heat island mitigation benefits from targeted street tree planting.", "Urban Science", 2023, 205),
        ("Historical Shipwreck Sonar Reconstruction", "Side-scan bathymetric neural fields assemble sharp 3D meshes of deep-sea timber hulls in murky currents.", "Oceanography", 2022, 145),
        ("Beeswax Comb Structural Optimization", "Generative structural mechanics explains hexagonal packing transitions observed across feral honeybee nests.", "Biophysics", 2023, 88),
        ("Sub-Seasonal Monsoon Ensembles", "Probabilistic spherical graph weather models forecast regional rainfall anomalies four weeks in advance.", "Meteorology", 2024, 710),
    ]
    for o in outliers:
        add_row(*o)

    return rows


def _generate_books(seed: int = 404) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    used_titles: set[str] = set()
    rows: List[Dict[str, object]] = []
    idx = 1

    def add_row(title: str, desc: str, genre: str, year: int, rating: float) -> None:
        nonlocal idx
        used_titles.add(title)
        rows.append(
            {
                "id": f"bk_{idx:04d}",
                "title": title,
                "description": desc,
                "genre": genre,
                "year": year,
                "rating": round(rating, 1),
            }
        )
        idx += 1

    anchors = [
        ("Letters on Quiet Absurdity", "A stark meditation on freedom, alienation, and authentic meaning when stripped of comforting illusions, tracing how conscious rebellion turns existential dread into lucid joy.", "Existential Philosophy", 1954, 4.5),
        ("The Discipline of Stillness", "Notebook reflections from a classical statesman practicing Stoic self-command, gratitude, and rational composure against grief, betrayal, and fleeting imperial power.", "Stoicism & Ethics", 180, 4.6),
        ("Atlas of Glass Suns", "Across an arid desert planet hoarding ancient rainwater canals, competing noble houses and prophetic nomads clash over ecology, myth, and interstellar spice navigation.", "Speculative Fiction", 1968, 4.7),
        ("Embers of the Bronze Sea", "A sweeping multi-generation chronicle tracking diplomats, archers, and chroniclers through the rise and ruin of Mediterranean trading kingdoms and besieged citadels.", "Historical Epics", 2012, 4.4),
        ("The Predictive Mind", "Synthesizes neuroscience and Bayesian perception theory to argue our conscious reality is a controlled hallucination constantly corrected by sensory prediction errors.", "Cognitive Science", 2017, 4.5),
        ("Architects of the Republic", "Examines constitutional checks, democratic fragility, civic trust, and institutional design from Athenian assemblies to modern digital information commons.", "Political Theory", 2019, 4.3),
        ("Marrow House", "An atmospheric Gothic novel set inside a crumbling fenland manor where inherited letters, unreliable diaries, and brooding family secrets haunt three estranged sisters.", "Gothic & Literary Fiction", 1996, 4.2),
        ("Compound Networks", "Explains nonlinear feedback loops, systemic leverage, scarcity pricing, and emergent market crashes across global supply chains and central banking history.", "Economics & Systems", 2021, 4.4),
        ("Unfinished Observatory", "An intimate portrait of a stubborn mathematician who overcame exile and archival neglect to reshape twentieth-century topology and celestial mechanics.", "Biography & Memoirs", 2015, 4.5),
    ]
    for a in anchors:
        add_row(*a)

    themes = [
        {
            "genre": "Existential Philosophy",
            "t1": ["Being", "Lucid", "Absurd", "Quiet", "Solitude", "Finite", "Echoes", "Horizon", "Shadow", "Bare"],
            "t2": ["Freedom", "Revolt", "Void", "Existence", "Condition", "Meaning", "Doubt", "Choice", "Silence", "Moment"],
            "body": ["interrogates radical human responsibility amidst an indifferent cosmos", "traces anxiety, authenticity, and the courageous embrace of mortality", "examines how absurd repetition reveals quiet defiance and personal dignity", "contrasts bad-faith conformity with painfully honest self-creation"],
            "style": ["written in aphoristic philosophical prose balancing rigor with lyrical melancholy.", "inviting readers to reconsider freedom, despair, and everyday presence."],
            "years": (1848, 2024),
            "ratings": (3.9, 4.8),
            "target": 55,
        },
        {
            "genre": "Stoicism & Ethics",
            "t1": ["Calm", "Virtue", "Inner", "Clear", "Temper", "Measured", "Steady", "Iron", "Civic", "Simple"],
            "t2": ["Citadel", "Compass", "Duty", "Judgement", "Resolve", "Practice", "Reason", "Mind", "Path", "Wisdom"],
            "body": ["distills ancient Stoic maxims on distinguishing controllable virtue from fortune", "meditates on anger mastery, humility, mortality, and compassionate civic duty", "guides moral discernment under adversity through concise reflective journals", "connects Aristotelian flourishing with disciplined daily habits of character"],
            "style": ["offering grounded ethical clarity free of hollow modern slogans.", "shaped as timeless bedside essays for turbulent public and private hours."],
            "years": (65, 2025),
            "ratings": (4.0, 4.8),
            "target": 55,
        },
        {
            "genre": "Speculative Fiction",
            "t1": ["Clockwork", "Orbital", "Amber", "Dune", "Echo", "Glass", "Velvet", "Starlight", "Pale", "Fractured"],
            "t2": ["Archipelago", "Archive", "Colony", "Chronicle", "Meridian", "Canticle", "Garden", "Signal", "Loom", "Horizon"],
            "body": ["imagines fragile post-scarcity habitats navigating memory erosion and ecology", "weaves speculative linguistics, alien diplomacy, and deep-time civilization arcs", "probes how synthetic minds reshape law, ritual, grief, and human kinship", "follows reluctant cartographers decoding forgotten terraforming engines across moons"],
            "style": ["combining lush worldbuilding with incisive anthropological curiosity.", "lingering with quiet wonder long after the final chapter fades."],
            "years": (1955, 2025),
            "ratings": (3.8, 4.8),
            "target": 55,
        },
        {
            "genre": "Historical Epics",
            "t1": ["Crimson", "Iron", "Northern", "Silk", "Bronze", "Autumn", "Marble", "Salt", "Winter", "Imperial"],
            "t2": ["Caravan", "Dynasty", "Siege", "River", "Crown", "Chronicle", "Harbor", "Empire", "Banner", "Ledger"],
            "body": ["traces merchants, scribes, and generals caught in shifting imperial borders", "recreates medieval guild rivalries, maritime trade storms, and palace intrigue", "follows three intertwined families enduring famine, revolution, and reconstruction", "excavates quiet ordinary courage behind monumental textbook treaties"],
            "style": ["immersed in vivid archival period texture and unforgettable character arcs.", "sweeping patiently across decades of ambition, betrayal, and endurance."],
            "years": (1960, 2025),
            "ratings": (3.9, 4.7),
            "target": 55,
        },
        {
            "genre": "Cognitive Science",
            "t1": ["Wired", "Plastic", "Hidden", "Thinking", "Neural", "Biased", "Lucid", "Pattern", "Adaptive", "Inner"],
            "t2": ["Brain", "Illusion", "Memory", "Circuit", "Mind", "Intuition", "Attention", "Model", "Reason", "Sense"],
            "body": ["unpacks cognitive heuristics, dual-process reasoning, and systematic judgment errors", "explains neuroplasticity, sleep consolidation, and embodied spatial perception", "bridges evolutionary psychology with computational Bayesian inference models", "demonstrates how language metaphors sculpt subjective attention and memory"],
            "style": ["translating dense empirical lab studies into gripping lucid storytelling.", "illuminating the hidden machinery behind everyday decisions and belief."],
            "years": (1994, 2025),
            "ratings": (3.9, 4.8),
            "target": 55,
        },
        {
            "genre": "Political Theory",
            "t1": ["Sovereign", "Civic", "Common", "Open", "Fragile", "Moral", "Public", "Modern", "Shared", "Global"],
            "t2": ["Contract", "Commons", "Republic", "Order", "Justice", "Power", "Liberty", "State", "Sphere", "Charter"],
            "body": ["scrutinizes constitutional legitimacy, checks and balances, and bureaucratic inertia", "evaluates egalitarian justice, pluralism, and obligations across polarised societies", "analyzes how media ecosystems and patronage networks reshape democratic consent", "contrasts classical republican freedom with modern algorithmic governance"],
            "style": ["argued with balanced historical rigor and crisp institutional clarity.", "essential reading for understanding power, law, and collective self-rule."],
            "years": (1950, 2025),
            "ratings": (3.8, 4.6),
            "target": 55,
        },
        {
            "genre": "Gothic & Literary Fiction",
            "t1": ["Bleak", "Ashen", "Silent", "Misty", "Orchard", "Hollow", "Weeping", "Velvet", "Gilded", "Sunken"],
            "t2": ["Manor", "Elegy", "Fable", "Winter", "Estate", "Sonata", "Moor", "Portrait", "Chapel", "Secret"],
            "body": ["unravels decaying aristocratic bloodlines haunted by buried correspondence", "explores bittersweet nostalgia, memory distortion, and unspoken family resentments", "inhabits rain-battered estates where weather mirrors fractured psychological grief", "frames intimate coming-of-age disillusionment through luminous unreliable narration"],
            "style": ["crafted in haunting atmospheric prose steeped in psychological nuance.", "moving gracefully between restrained tragedy and startling tenderness."],
            "years": (1890, 2025),
            "ratings": (3.7, 4.7),
            "target": 55,
        },
        {
            "genre": "Economics & Systems",
            "t1": ["Marginal", "Complex", "Liquid", "Hidden", "Dynamic", "Fragile", "Network", "Capital", "Zero-Sum", "Long"],
            "t2": ["Market", "Cycle", "Leverage", "Systems", "Ledger", "Growth", "Trade", "Incentive", "Bubble", "Wealth"],
            "body": ["models feedback loops, compounding tail risk, and cascading credit contractions", "dissects trade specialization, energy productivity, and demographic transitions", "traces monetary policy eras from gold-standard pegs to modern central banking", "reveals perverse institutional incentives distorting healthcare, housing, and tech"],
            "style": ["grounded in clean empirical charts and brisk real-world case histories.", "making complex macroeconomic systems intuitive without oversimplifying."],
            "years": (1985, 2025),
            "ratings": (3.9, 4.7),
            "target": 54,
        },
        {
            "genre": "Biography & Memoirs",
            "t1": ["Unlikely", "Restless", "Quiet", "Paper", "Northern", "First", "Solitary", "Measured", "Luminous", "Forged"],
            "t2": ["Portrait", "Life", "Notebook", "Odyssey", "Memoir", "Pioneer", "Letters", "Witness", "Journey", "Craft"],
            "body": ["chronicles a pioneering scientist navigating prejudice, doubt, and breakthrough", "recounts intimate childhood resilience, exile, and hard-won artistic voice", "examines decades of diaries, rivalry, and obsessive dedication to mastery", "captures the fragile humanity and contradictions behind iconic public legacies"],
            "style": ["told with unflinching candor, rich archival detail, and deep empathy.", "leaving an enduring portrait of curiosity, grit, and quiet reinvention."],
            "years": (1975, 2025),
            "ratings": (4.0, 4.8),
            "target": 54,
        },
    ]

    for th in themes:
        for _ in range(th["target"]):
            title = _make_unique_title(rng, th["t2"], used_titles, th["t1"], th["t2"])
            desc = f"This work {rng.choice(th['body'])}, {rng.choice(th['style'])}"
            add_row(title, desc, th["genre"], rng.randint(*th["years"]), rng.uniform(*th["ratings"]))

    outliers = [
        ("The Saltwater Cookbook of Forgotten Islands", "Culinary travelogue preserving sea-kelp broths, smoked fish stews, and oral history across remote Atlantic fishing villages.", "Food & Travel", 2021, 4.4),
        ("Geometry of Origami Cranes", "Illustrated craft manual connecting Japanese paper-folding axioms with deployable spacecraft solar-array engineering.", "Design & Craft", 2019, 4.5),
        ("Field Guide to Nocturnal Moths", "Hand-painted naturalist encyclopedia documenting bioluminescent markings and pollination cycles of temperate woodland moths.", "Nature Science", 2022, 4.6),
        ("Architecture of Silent Libraries", "Photographic essay celebrating daylighting, timber acoustics, and contemplative reading rooms from Kyoto to Helsinki.", "Architecture", 2023, 4.7),
        ("History of Typewriter Ribbons", "Quirky industrial history exploring inked fabric manufacturing, newsroom ergonomics, and mechanical font aesthetics.", "Microhistory", 2018, 4.1),
        ("Physics of Jazz Drumming", "Acoustic analysis of ride-cymbal swing timing, snare overtones, and micro-rubato groove perception in live trios.", "Music Theory", 2020, 4.3),
        ("Cartography of Imaginary Coasts", "Catalog of medieval sea-monster charts, phantom islands, and earnest miscalculations that shaped early navigation.", "Cartography", 2017, 4.4),
        ("Manual of Dry-Stone Walls", "Practical masonry treatise teaching mortarless granite fitting techniques surviving centuries of highland frost.", "Crafts", 2016, 4.2),
        ("Botany of Urban Crack Weeds", "Poetic field study profiling resilient wildflowers colonizing asphalt fissures, subway grates, and abandoned rail yards.", "Ecology", 2024, 4.5),
        ("Evolution of Chess Endgames", "Visual anthology tracing classic rook-and-pawn tactical motifs from Renaissance studies to neural engine tablebases.", "Games", 2021, 4.6),
        ("Acoustics of Alpine Bells", "Ethnographic sound study examining bronze foundry alloys and valley echo communication among Swiss mountain herders.", "Anthropology", 2022, 4.0),
        ("Handbook of Amateur Radio Propagation", "Technical primer on solar-cycle ionospheric bounce, Morse CW DXing, and emergency off-grid antenna tuning.", "Engineering", 2020, 4.4),
        ("Colors of Mineral Pigments", "Art-history chronicle tracking lapis lazuli trade routes, burnt sienna quarries, and toxic Victorian emerald dyes.", "Art History", 2019, 4.7),
        ("Meteorology of Cloud Shadows", "Meditative sky-watching guide decoding lenticular formations, virga curtains, and twilight crepuscular rays.", "Natural History", 2023, 4.3),
        ("Secret Life of Freight Containers", "Logistics narrative following standardized corrugated steel boxes across ports, customs yards, and rail interchanges.", "Logistics", 2018, 4.2),
        ("Art of Restoring Mechanical Watches", "Step-by-step horological essay on balance-wheel hairsprings, ruby jewel bearings, and hand-blued steel screws.", "Horology", 2022, 4.6),
    ]
    for o in outliers:
        add_row(*o)

    return rows


def _generate_games(seed: int = 505) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    used_titles: set[str] = set()
    rows: List[Dict[str, object]] = []
    idx = 1

    def add_row(title: str, desc: str, genre: str, year: int, rating: float) -> None:
        nonlocal idx
        used_titles.add(title)
        rows.append(
            {
                "id": f"gm_{idx:04d}",
                "title": title,
                "description": desc,
                "genre": genre,
                "year": year,
                "rating": round(rating, 1),
            }
        )
        idx += 1

    anchors = [
        ("Ashen Ring of Cinder", "Brutal stamina-based action RPG across an interconnected ruined kingdom filled with towering fog-gate bosses, dodge-roll parries, cryptic item lore, and unforgiving bonfire checkpoints.", "Soulslike Action RPG", 2022, 9.5),
        ("Imperium Horizon VI", "Turn-based grand strategy 4X empire builder balancing hexagonal city districts, diplomacy treaties, scientific tech trees, and tense late-game nuclear deterrence.", "Grand Strategy & 4X", 2020, 9.0),
        ("Hollow Caverns", "Hand-drawn interconnected subterranean Metroidvania celebrating tight aerial nail combat, hidden charm synergies, atmospheric piano scores, and rewarding backtracking.", "Metroidvania Platformer", 2017, 9.3),
        ("Spire of Iron Cards", "Tightly tuned tactical roguelike deckbuilder demanding relic combo crafting, enemy intent calculation, aggressive deck thinning, and brutal ascension climbs.", "Tactical Roguelike", 2019, 9.1),
        ("Prey: Talos Station", "First-person immersive sim set aboard a haunted retro-futuristic orbital station encouraging physics hacking, vent stealth, foam-cannon traversal, and emergent problem solving.", "Immersive Sim", 2017, 8.9),
        ("Echoes of Oxenfree", "Choice-driven supernatural narrative adventure using seamless walk-and-talk radio tuning dialogue where teenage friends accidentally tear open coastal time rifts.", "Narrative Adventure", 2016, 8.7),
        ("Cedar Creek Valley", "Restorative cozy life sim blending seasonal crop harvests, pixel-art village festivals, mine foraging, animal care, and heartfelt friendships at your own pace.", "Cozy Life Sim", 2016, 9.2),
        ("Protocol Zero: Breach", "High-stakes 5v5 competitive tactical shooter emphasizing crisp spray recoil control, pixel-angle site holds, utility smoke executes, and split-second eco-round calls.", "Competitive Tactical FPS", 2020, 8.8),
        ("Starfall Odyssey", "Expansive open-world sci-fi RPG pairing deep branching faction quests, ship-to-ship orbital boarding, alien ruins scanning, and companion loyalty arcs.", "Open-World Sci-Fi RPG", 2023, 8.9),
    ]
    for a in anchors:
        add_row(*a)

    themes = [
        {
            "genre": "Soulslike Action RPG",
            "t1": ["Ashen", "Hollow", "Iron", "Cinder", "Crimson", "Shattered", "Abyssal", "Pale", "Gilded", "Sunken"],
            "t2": ["Citadel", "Oath", "Blade", "Sanctum", "Vigil", "Throne", "Chalice", "Relic", "Warden", "Lament"],
            "core": ["demands razor-tight parry timings, stamina discipline, and deliberate dodge-rolling", "punishes greed across brooding gothic cathedrals and interlocking shortcut elevators", "pairs colossal multi-phase boss choreography with haunting pipe-organ crescendos", "rewards observant builds experimenting with curved blades, poise breaks, and pyromancy"],
            "extra": ["Environmental storytelling replaces blunt exposition at every ember-lit shrine."],
            "years": (2014, 2025),
            "ratings": (7.8, 9.6),
            "target": 55,
        },
        {
            "genre": "Grand Strategy & 4X",
            "t1": ["Stellar", "Imperial", "Sovereign", "Eternal", "Continental", "Pax", "Civic", "Orbital", "Merchant", "Iron"],
            "t2": ["Dynasty", "Dominion", "Consensus", "Atlas", "Mandate", "Frontier", "Chronicle", "Senate", "Trade", "Empire"],
            "core": ["orchestrates centuries of border diplomacy, espionage webs, and trade monopolies", "challenges players to balance food logistics, infrastructure grids, and scientific eras", "simulates cascading economic sanctions across dynamic hexagonal and star-lane maps", "supports asymmetrical factions pursuing cultural, technological, or conquest victories"],
            "extra": ["Every quiet turn sparks nail-biting geopolitical gambles hours down the line."],
            "years": (2013, 2025),
            "ratings": (7.6, 9.3),
            "target": 55,
        },
        {
            "genre": "Metroidvania Platformer",
            "t1": ["Subterranean", "Verdant", "Crystal", "Lunar", "Misty", "Cobalt", "Clockwork", "Sunken", "Glass", "Rune"],
            "t2": ["Depths", "Spire", "Labyrinth", "Hollow", "Echo", "Vault", "Ascent", "Passage", "Ruins", "Shrine"],
            "core": ["weaves sprawling hand-crafted biomes unlocked through double-jump and dash relics", "blends fluid aerial pogo combat with razor-sharp precision spike platforming", "rewards curious mapmakers hunting secret breakable walls and cryptic lore tablets", "balances serene atmospheric exploration with exhilarating bullet-pattern boss duels"],
            "extra": ["Crisp responsive controls make revisiting early corridors feel empowering."],
            "years": (2015, 2025),
            "ratings": (7.7, 9.4),
            "target": 55,
        },
        {
            "genre": "Tactical Roguelike",
            "t1": ["Dead", "Void", "Crimson", "Dice", "Arcane", "Shifting", "Iron", "Neon", "Rift", "Gilded"],
            "t2": ["Spire", "Shuffle", "Gambit", "Descent", "Grid", "Hand", "Draft", "Loop", "Crown", "Breach"],
            "core": ["crafts endlessly replayable runs from synergistic cards, relics, and tactical grids", "forces tough risk-reward choices between healing shrines and brutal elite encounters", "combines deterministic turn-based positioning with explosive combo chain triggers", "tracks escalating ascension modifiers demanding lean disciplined build adaptation"],
            "extra": ["Defeat immediately teaches sharper sequencing for the very next attempt."],
            "years": (2016, 2025),
            "ratings": (7.8, 9.3),
            "target": 55,
        },
        {
            "genre": "Immersive Sim",
            "t1": ["System", "Dishonored", "Phantom", "Silent", "Clockwork", "Glass", "Shadow", "Proxy", "Zero", "Vector"],
            "t2": ["Protocol", "Facility", "Contract", "Station", "District", "Corridor", "Sector", "Lock", "Manifest", "Vault"],
            "core": ["empowers players to stack stealth, hacking, physics gadgets, and ventilation routes", "simulates systemic AI patrol alertness responding dynamically to sound and light", "gives every locked office five inventive solutions from disguises to rewiring turrets", "rewards curious note-reading with keypad codes, secret vents, and moral crossroads"],
            "extra": ["Tight sandbox architecture turns every player plan into a memorable heist."],
            "years": (2012, 2025),
            "ratings": (7.7, 9.2),
            "target": 55,
        },
        {
            "genre": "Narrative Adventure",
            "t1": ["Quiet", "Autumn", "Coastal", "Forgotten", "Paper", "Midnight", "Whispering", "Amber", "Lost", "Last"],
            "t2": ["Letters", "Lighthouse", "Crossing", "Signal", "Summer", "Mystery", "Echoes", "Harbor", "Road", "Voyage"],
            "core": ["anchors branching emotional choices inside natural witty ensemble voice acting", "unfolds bittersweet coming-of-age secrets across illustrated seaside towns", "lets subtle silence and timed dialogue responses alter lifelong friendships", "pairs gentle environmental puzzles with haunting acoustic indie soundtracks"],
            "extra": ["Focused five-hour pacing hits harder than bloated hundred-hour epics."],
            "years": (2014, 2025),
            "ratings": (7.6, 9.2),
            "target": 55,
        },
        {
            "genre": "Cozy Life Sim",
            "t1": ["Sunlit", "Clover", "Harbor", "Meadow", "Willow", "Honey", "Maple", "Matcha", "Berry", "Starlight"],
            "t2": ["Valley", "Village", "Cafe", "Orchard", "Cottage", "Garden", "Market", "Bakery", "Island", "Farm"],
            "core": ["invites relaxing days tending seasonal crops, artisan jams, and cozy carpentry", "celebrates eccentric neighbors, lantern festivals, fishing piers, and museum collections", "replaces stressful failure states with gentle decoration freedom and soft acoustic loops", "encourages slow discovery across changing spring blossoms, autumn rains, and snow"],
            "extra": ["Every cozy evening ends with tangible charm added to your growing town."],
            "years": (2016, 2025),
            "ratings": (7.5, 9.3),
            "target": 55,
        },
        {
            "genre": "Competitive Tactical FPS",
            "t1": ["Breach", "Strike", "Apex", "Cipher", "Vector", "Shadow", "Tactical", "Zero", "Pulse", "Vanguard"],
            "t2": ["Protocol", "Ops", "Arena", "Point", "Sector", "Force", "Line", "Callout", "Round", "Zero"],
            "core": ["pits disciplined 5v5 squads in round-based bomb defusal with lethal headshots", "rewards map callouts, flash timing, smoke walls, and tight recoil control", "layers team economy management so pistol rounds dictate crucial rifle buys", "operates at ultra-responsive 128-tick netcode tuned for razor-edge esports duels"],
            "extra": ["Clutch 1v3 defuses deliver unmatched adrenaline on crisp competitive maps."],
            "years": (2015, 2025),
            "ratings": (7.4, 9.1),
            "target": 54,
        },
        {
            "genre": "Open-World Sci-Fi RPG",
            "t1": ["Astral", "Helios", "Nebula", "Frontier", "Solaris", "Vega", "Exo", "Cobalt", "Aegis", "Nova"],
            "t2": ["Odyssey", "Reach", "Horizon", "Drift", "Expanse", "Colony", "Legacy", "Sector", "Pulse", "Frontier"],
            "core": ["spans seamless alien moons with branching faction allegiances and dialog checks", "blends customizable starship dogfights with squad-based tactical cover firefights", "uncovers ancient precursor ruins through scanner puzzles and moral dilemmas", "weaves deep crafting trees, cybernetic upgrades, and unforgettable crew banter"],
            "extra": ["Hundreds of handcrafted side quests reward curiosity across vast star systems."],
            "years": (2015, 2025),
            "ratings": (7.5, 9.3),
            "target": 54,
        },
    ]

    for th in themes:
        for _ in range(th["target"]):
            title = _make_unique_title(rng, th["t2"], used_titles, th["t1"], th["t2"])
            desc = f"This game {rng.choice(th['core'])}. {rng.choice(th['extra'])}"
            add_row(title, desc, th["genre"], rng.randint(*th["years"]), rng.uniform(*th["ratings"]))

    outliers = [
        ("PowerWash Zen", "Satisfying high-pressure hose simulation stripping thick mud and grime off suburban patios, skateparks, and vintage fire trucks.", "Simulation", 2022, 8.5),
        ("Untitled Goose Chaos", "Slapstick stealth sandbox starring a mischievous village goose honking, stealing spectacles, and locking gardeners outside.", "Comedy Stealth", 2019, 8.3),
        ("Rhythm Doctor Clinic", "One-button musical rhythm puzzle where players press spacebar strictly on the seventh beat to defibrillate synced heartbeats.", "Rhythm Puzzle", 2021, 8.8),
        ("Return of the Obra Dinn", "Monochrome 1-bit maritime deduction mystery identifying sixty vanished crew members using a supernatural death-moment pocket watch.", "Deduction Puzzle", 2018, 9.4),
        ("Baba Is You Logic", "Mind-bending block-pushing puzzle letting players physically rewrite game rules like 'WATER IS STOP' or 'WALL IS YOU'.", "Logic Puzzle", 2019, 9.1),
        ("Papers Please Border", "Tense dystopian document-inspection desk sim stamping visas, spotting subtle forged seals, and rationing family heat.", "Bureaucratic Sim", 2013, 9.0),
        ("Unpacking Rooms", "Silent meditative puzzle unpacking moving boxes across eight life stages where every toothbrush placement tells a story.", "Zen Puzzle", 2021, 8.6),
        ("Chants of Sennaar", "Linguistic puzzle adventure deciphering five fictional glyph languages by observing fresco context and town conversations.", "Language Puzzle", 2023, 8.9),
        ("Balatro Poker Engine", "Hypnotic rogue-poker combo builder multiplying chips with chaotic jokers, tarot modifiers, and dazzling CRT audio feedback.", "Poker Roguelike", 2024, 9.3),
        ("Trombone Champ", "Hilariously expressive musical toot simulator grading pitch slides across classical anthems with flying baboons.", "Music Comedy", 2022, 8.1),
        ("Dredge Dark Fishing", "Eerie eldritch fishing trawler sim balancing daylight catches, tetris hull cargo, and sanity-warping midnight ocean fog.", "Horror Fishing", 2023, 8.7),
        ("Hardspace Shipbreaker", "Zero-gravity industrial salvage sim slicing decommissioned spacecraft hulls carefully around pressurized reactors and fuel lines.", "Sci-Fi Job Sim", 2022, 8.4),
        ("A Short Hike", "Breezy island climbing adventure gliding from sandy coves to snowy mountain peaks with tiny charming bird conversations.", "Micro Adventure", 2019, 8.9),
        ("Pentiment Abbey", "Sixteenth-century illuminated manuscript murder mystery where typography shifts dynamically to match each villager's literacy.", "Historical Mystery", 2022, 9.0),
        ("Mini Metro Transit", "Minimalist vector subway planner routing growing geometric commuter shapes across rivers before overcrowded stations fail.", "Transit Strategy", 2015, 8.5),
        ("Katamari Damacy Roll", "Joyfully absurd physics ball-roller sweeping thumbtacks, noodles, sedans, and skyscrapers into glowing celestial stars.", "Arcade Absurd", 2018, 8.8),
    ]
    for o in outliers:
        add_row(*o)

    return rows


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ai_papers_rows = _generate_ai_papers()
    anime_rows = _generate_anime()
    books_rows = _generate_books()
    cinema_rows = _generate_cinema()
    leetcode_rows = _generate_leetcode()
    games_rows = _generate_games()

    _write_csv(DATA_DIR / "ai_papers.csv", ["id", "title", "description", "topic", "year", "citations"], ai_papers_rows)
    _write_csv(DATA_DIR / "anime.csv", ["id", "title", "description", "genre", "year", "score"], anime_rows)
    _write_csv(DATA_DIR / "books.csv", ["id", "title", "description", "genre", "year", "rating"], books_rows)
    _write_csv(DATA_DIR / "cinema.csv", ["id", "title", "description", "genre", "year", "rating"], cinema_rows)
    _write_csv(DATA_DIR / "leetcode.csv", ["id", "title", "description", "difficulty", "topic", "acceptance_rate"], leetcode_rows)
    _write_csv(DATA_DIR / "games.csv", ["id", "title", "description", "genre", "year", "rating"], games_rows)

    print(f"ai_papers.csv: {len(ai_papers_rows)} rows -> {DATA_DIR / 'ai_papers.csv'}")
    print(f"anime.csv:     {len(anime_rows)} rows -> {DATA_DIR / 'anime.csv'}")
    print(f"books.csv:     {len(books_rows)} rows -> {DATA_DIR / 'books.csv'}")
    print(f"cinema.csv:    {len(cinema_rows)} rows -> {DATA_DIR / 'cinema.csv'}")
    print(f"leetcode.csv:  {len(leetcode_rows)} rows -> {DATA_DIR / 'leetcode.csv'}")
    print(f"games.csv:     {len(games_rows)} rows -> {DATA_DIR / 'games.csv'}")


if __name__ == "__main__":
    main()
