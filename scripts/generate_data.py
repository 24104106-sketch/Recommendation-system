"""Data generation script for CineMatch.

Generates reproducible movies.csv and ratings.csv datasets with realistic
user taste clusters (Sci-Fi, Romance, Horror, Animation/Fantasy, Crime/Comedy).
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

SEED = 42

MOVIES_DATA = [
    # Sci-Fi / Action
    (
        1,
        "Inception",
        2010,
        "Action|Sci-Fi|Thriller",
        "A thief who steals corporate secrets through dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.",
        "dreams,mind-bending,subconscious,heist,Christopher Nolan",
    ),
    (
        2,
        "The Matrix",
        1999,
        "Action|Sci-Fi",
        "When a beautiful stranger leads computer hacker Neo to a forbidding underworld, he discovers the shocking truth--the life he knows is the elaborate deception of an evil cyber-intelligence.",
        "cyberpunk,simulation,virtual reality,keanu reeves,action",
    ),
    (
        3,
        "Interstellar",
        2014,
        "Adventure|Drama|Sci-Fi",
        "When Earth becomes uninhabitable in the future, a farmer and ex-NASA pilot, Joseph Cooper, is tasked to pilot a spacecraft, along with a team of researchers, to find a new planet for humans.",
        "space,black hole,relativity,time travel,emotional",
    ),
    (
        4,
        "Blade Runner 2049",
        2017,
        "Action|Drama|Sci-Fi",
        "Young Blade Runner K's discovery of a long-buried secret leads him to track down former Blade Runner Rick Deckard, who's been missing for thirty years.",
        "dystopia,replicant,cyberpunk,noir,ai",
    ),
    (
        5,
        "The Terminator",
        1984,
        "Action|Sci-Fi",
        "A human soldier is sent from 2029 to 1984 to stop an almost indestructible cyborg killing machine, sent from the same year, which has been programmed to execute a young woman.",
        "cyborg,time travel,arnold schwarzenegger,killer robot,survival",
    ),
    (
        6,
        "Terminator 2: Judgment Day",
        1991,
        "Action|Sci-Fi",
        "A cyborg, identical to the one who failed to kill Sarah Connor, must now protect her ten-year-old son John from an even more advanced and powerful cyborg.",
        "cyborg,action,sequel,time travel,masterpiece",
    ),
    (
        7,
        "Arrival",
        2016,
        "Drama|Mystery|Sci-Fi",
        "A linguist works with the military to communicate with alien lifeforms after twelve mysterious spacecraft appear around the world.",
        "aliens,linguistics,first contact,time,philosophical",
    ),
    (
        8,
        "Alien",
        1979,
        "Horror|Sci-Fi",
        "The crew of a commercial spacecraft encounters a deadly lifeform after investigating an unknown transmission.",
        "outer space,creature feature,xenomorph,claustrophobic,sigourney weaver",
    ),
    (
        9,
        "Aliens",
        1986,
        "Action|Adventure|Sci-Fi",
        "Decades after surviving the Nostromo incident, Ellen Ripley is sent back to LV-426 alongside a squad of Colonial Marines to investigate a lost colony.",
        "action,marines,xenomorph,intense,james cameron",
    ),
    (
        10,
        "The Prestige",
        2006,
        "Drama|Mystery|Sci-Fi",
        "After a tragic accident, two stage magicians in 1890s London engage in a battle to create the ultimate illusion while sacrificing everything they have to outwit each other.",
        "magic,rivalry,obsessive,twist,victorian",
    ),
    (
        11,
        "Ex Machina",
        2014,
        "Drama|Sci-Fi|Thriller",
        "A young programmer is selected to participate in a ground-breaking experiment in synthetic intelligence by evaluating the human qualities of a highly advanced humanoid A.I.",
        "artificial intelligence,turing test,manipulation,android,claustrophobic",
    ),
    (
        12,
        "2001: A Space Odyssey",
        1968,
        "Adventure|Sci-Fi",
        "After uncovering a mysterious artifact buried beneath the Lunar surface, a spacecraft is sent to Jupiter to find its origins - a spacecraft manned by two men and the supercomputer H.A.L. 9000.",
        "monolith,ai,kubrick,evolution,philosophical",
    ),
    (
        13,
        "Star Wars: Episode IV - A New Hope",
        1977,
        "Action|Adventure|Fantasy|Sci-Fi",
        "Luke Skywalker joins forces with a Jedi Knight, a cocky pilot, a Wookiee and two droids to save the galaxy from the Empire's world-destroying battle station.",
        "space opera,jedi,empire,classic,rebels",
    ),
    (
        14,
        "Star Wars: Episode V - The Empire Strikes Back",
        1980,
        "Action|Adventure|Fantasy|Sci-Fi",
        "After the Empire overpowers the Rebel Alliance, Luke Skywalker begins his Jedi training with Yoda, while his friends are pursued across the galaxy by Darth Vader.",
        "jedi,darth vader,sequel,space opera,dark",
    ),
    # Romance / Drama
    (
        15,
        "Titanic",
        1997,
        "Drama|Romance",
        "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious, ill-fated R.M.S. Titanic.",
        "shipwreck,forbidden love,epic,leonardo dicaprio,kate winslet",
    ),
    (
        16,
        "La La Land",
        2016,
        "Comedy|Drama|Music|Romance",
        "While navigating their careers in Los Angeles, a pianist and an actress fall in love while attempting to reconcile their aspirations for the future.",
        "musical,jazz,hollywood,bittersweet,romance",
    ),
    (
        17,
        "The Notebook",
        2004,
        "Drama|Romance",
        "An elderly man reads to a woman with dementia the story of two young lovers who were separated by social differences.",
        "lovers,epic romance,heartbreaking,nicholas sparks,summer",
    ),
    (
        18,
        "Pride & Prejudice",
        2005,
        "Drama|Romance",
        "Sparks fly when spirited Elizabeth Bennet meets single, rich, and proud Mr. Darcy. But Mr. Darcy reluctantly finds himself falling in love with a woman beneath his class.",
        "period drama,jane austen,mr darcy,enemies to lovers,classic",
    ),
    (
        19,
        "Before Sunrise",
        1995,
        "Drama|Romance",
        "A young man and woman meet on a train in Europe, and wind up spending one evening together in Vienna. Unfortunately, both know this will probably be their only night together.",
        "vienna,dialogue,conversational,walking,one night",
    ),
    (
        20,
        "Before Sunset",
        2004,
        "Drama|Romance",
        "Nine years after Jesse and Celine first met, they encounter each other again on the French leg of Jesse's book tour.",
        "paris,reunion,dialogue,real time,love",
    ),
    (
        21,
        "Casablanca",
        1942,
        "Drama|Romance|War",
        "A cynical expatriate American cafe owner struggles to decide whether or not to help his former lover and her fugitive husband escape the Nazis in French Morocco.",
        "classic,wwii,morocco,sacrifice,noir",
    ),
    (
        22,
        "Her",
        2013,
        "Drama|Romance|Sci-Fi",
        "In a near future, a lonely writer develops an unlikely relationship with an operating system designed to meet his every need.",
        "ai,loneliness,future,voice,heartfelt",
    ),
    (
        23,
        "Eternal Sunshine of the Spotless Mind",
        2004,
        "Drama|Romance|Sci-Fi",
        "When their relationship turns sour, a couple undergoes a medical procedure to have each other erased from their memories.",
        "memory,breakup,surreal,charlie kaufman,jim carrey",
    ),
    (
        24,
        "About Time",
        2013,
        "Comedy|Drama|Fantasy|Romance",
        "At the age of 21, Tim discovers he can travel in time and change what happens and has happened in his own life. His decision to make his world a better place by getting a girlfriend turns out not to be as easy as you might think.",
        "time travel,family,wholesome,london,father-son",
    ),
    (
        25,
        "Call Me by Your Name",
        2017,
        "Drama|Romance",
        "In 1980s Italy, romance blossoms between a seventeen-year-old student and the older man hired as his father's research assistant.",
        "summer,italy,first love,coming of age,aesthetic",
    ),
    # Horror / Thriller
    (
        26,
        "The Shining",
        1980,
        "Drama|Horror",
        "A family heads to an isolated hotel for the winter where a sinister presence influences the father into violence, while his psychic son sees horrific forebodings from both past and future.",
        "isolation,overlook hotel,stephen king,jack nicholson,haunted hotel",
    ),
    (
        27,
        "Psycho",
        1960,
        "Horror|Mystery|Thriller",
        "A Phoenix secretary embezzles $40,000 from her employer's client, goes on the run and checks into a remote motel run by a young man under the domination of his mother.",
        "hitchcock,bates motel,shower scene,slasher,suspense",
    ),
    (
        28,
        "Get Out",
        2017,
        "Horror|Mystery|Thriller",
        "A young African-American visits his white girlfriend's parents for the weekend, where his simmering uneasiness about their reception of him reaches a boiling point.",
        "social commentary,suburban horror,hypnosis,jordan peele,paranoia",
    ),
    (
        29,
        "The Silence of the Lambs",
        1991,
        "Crime|Drama|Thriller",
        "A young F.B.I. cadet must receive the help of an incarcerated and manipulative cannibal killer to help catch another serial killer, a madman who skins his victims.",
        "hannibal lecter,fbi,serial killer,anthony hopkins,clarice starling",
    ),
    (
        30,
        "A Quiet Place",
        2018,
        "Drama|Horror|Sci-Fi",
        "A family struggles for survival in a world where most humans have been killed by blind but noise-sensitive creatures. They are forced to communicate in sign language to keep the creatures at bay.",
        "monsters,silence,survival,family,suspense",
    ),
    (
        31,
        "Hereditary",
        2018,
        "Drama|Horror|Mystery",
        "A grieving family is haunted by tragic and disturbing occurrences after the death of their secretive grandmother.",
        "grief,cult,seance,supernatural,disturbing",
    ),
    (
        32,
        "Se7en",
        1995,
        "Crime|Drama|Mystery|Thriller",
        "Two detectives, a rookie and a veteran, hunt a serial killer who uses the seven deadly sins as his motives.",
        "seven deadly sins,detectives,dark,twist,fincher",
    ),
    (
        33,
        "Zodiac",
        2007,
        "Crime|Drama|Mystery|Thriller",
        "Between 1968 and 1983, a San Francisco cartoonist becomes an amateur detective obsessed with tracking down the Zodiac Killer, an unidentified individual who terrorizes Northern California with a killing spree.",
        "san francisco,investigation,fincher,true crime,journalism",
    ),
    (
        34,
        "Halloween",
        1978,
        "Horror|Thriller",
        "Fifteen years after murdering his sister on Halloween night 1963, Michael Myers escapes from a mental hospital and returns to the small town of Haddonfield, Illinois to kill again.",
        "michael myers,slasher,john carpenter,halloween,babysitter",
    ),
    (
        35,
        "The Conjuring",
        2013,
        "Horror|Mystery|Thriller",
        "Paranormal investigators Ed and Lorraine Warren work to help a family terrorized by a dark presence in their farmhouse.",
        "haunted house,demonic,warrens,possession,ghosts",
    ),
    # Animation / Fantasy / Adventure
    (
        36,
        "Spirited Away",
        2001,
        "Animation|Adventure|Family|Fantasy",
        "During her family's move to the suburbs, a sullen 10-year-old girl wanders into a world ruled by gods, witches, and spirits, and where humans are changed into beasts.",
        "studio ghibli,miyazaki,spirits,bathhouse,anime masterpiece",
    ),
    (
        37,
        "Toy Story",
        1995,
        "Animation|Adventure|Comedy|Family",
        "A cowboy doll is profoundly threatened and jealous when a new spaceman action figure supplants him as top toy in a boy's bedroom.",
        "pixar,woody,buzz lightyear,toys,nostalgia",
    ),
    (
        38,
        "Toy Story 2",
        1999,
        "Animation|Adventure|Comedy|Family",
        "When Woody is stolen by a toy collector, Buzz and his friends set out on a rescue mission to save him before he becomes a museum property with his roundup gang.",
        "pixar,sequel,woody,buzz,collector",
    ),
    (
        39,
        "Finding Nemo",
        2003,
        "Animation|Adventure|Comedy|Family",
        "After his son is captured in the Great Barrier Reef and taken to Sydney, a timid clownfish sets out on a journey to bring him home.",
        "ocean,pixar,clownfish,father-son,dory",
    ),
    (
        40,
        "The Lion King",
        1994,
        "Animation|Adventure|Drama|Family",
        "Lion prince Simba and his father are targeted by his bitter uncle, who wants to ascend the throne himself.",
        "disney,simba,africa,hamlet,musical",
    ),
    (
        41,
        "The Lord of the Rings: The Fellowship of the Ring",
        2001,
        "Action|Adventure|Drama|Fantasy",
        "A meek Hobbit from the Shire and eight companions set out on a journey to destroy the powerful One Ring and save Middle-earth from the Dark Lord Sauron.",
        "middle earth,frodo,gandalf,tolkien,one ring",
    ),
    (
        42,
        "The Lord of the Rings: The Two Towers",
        2002,
        "Action|Adventure|Drama|Fantasy",
        "While Frodo and Sam edge closer to Mordor with the help of the shifty Gollum, the divided fellowship makes a stand against Sauron's new ally, Saruman, and his hordes of Isengard.",
        "helm's deep,middle earth,gollum,aragorn,tolkien",
    ),
    (
        43,
        "The Lord of the Rings: The Return of the King",
        2003,
        "Action|Adventure|Drama|Fantasy",
        "Gandalf and Aragorn lead the World of Men against Sauron's army to draw his gaze from Frodo and Sam as they approach Mount Doom with the One Ring.",
        "epic finale,middle earth,oscar winner,battle,frodo",
    ),
    (
        44,
        "Harry Potter and the Sorcerer's Stone",
        2001,
        "Adventure|Family|Fantasy",
        "An orphaned boy enrolls in a school of wizardry, where he learns the truth about himself, his family and the terrible evil that haunts the magical world.",
        "hogwarts,magic,wizards,jk rowling,childhood",
    ),
    (
        45,
        "Harry Potter and the Prisoner of Azkaban",
        2004,
        "Adventure|Family|Fantasy",
        "Harry Potter, Ron and Hermione return to Hogwarts School of Witchcraft and Wizardry for their third year of study, where they delve into the mystery surrounding an escaped prisoner who poses a dangerous threat to the young wizard.",
        "sirius black,dementors,time-turner,cuaron,dark fantasy",
    ),
    (
        46,
        "WALL-E",
        2008,
        "Animation|Adventure|Family|Sci-Fi",
        "In the distant future, a small waste-collecting robot inadvertently embarks on a space journey that will ultimately decide the fate of mankind.",
        "robot,pixar,earth,love story,environmental",
    ),
    # Crime / Cult / Comedy
    (
        47,
        "Pulp Fiction",
        1994,
        "Crime|Drama",
        "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption.",
        "tarantino,non-linear,cult classic,dialogue,mobsters",
    ),
    (
        48,
        "The Big Lebowski",
        1998,
        "Comedy|Crime",
        "Ultimate L.A. slacker Jeff 'The Dude' Lebowski, mistaken for a millionaire of the same name, seeks restitution for a ruined rug and enlists his bowling buddies to get it.",
        "coen brothers,the dude,bowling,cult,quirky",
    ),
    (
        49,
        "Goodfellas",
        1990,
        "Biography|Crime|Drama",
        "The story of Henry Hill and his life in the mafia, covering his relationship with his wife Karen and his mob partners Jimmy Conway and Tommy DeVito.",
        "scorsese,mafia,organized crime,ray liotta,classic",
    ),
    (
        50,
        "The Godfather",
        1972,
        "Crime|Drama",
        "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant son.",
        "mafia,marlon brando,al pacino,corleone,masterpiece",
    ),
    (
        51,
        "The Godfather Part II",
        1974,
        "Crime|Drama",
        "The early life and career of Vito Corleone in 1920s New York City is portrayed, while his son, Michael, expands and tightens his grip on the family crime syndicate.",
        "sequel,de niro,al pacino,mafia,oscar winner",
    ),
    (
        52,
        "Fargo",
        1996,
        "Crime|Drama|Thriller",
        "Jerry Lundegaard's inept crime falls apart due to his and his henchmen's bungling and the persistent police work of the quite pregnant Marge Gunderson.",
        "coen brothers,minnesota,kidnapping,dark comedy,woodchipper",
    ),
    (
        53,
        "Knives Out",
        2019,
        "Comedy|Crime|Drama|Mystery",
        "A detective investigates the death of a patriarch of an eccentric, combative family.",
        "whodunit,benoit blanc,mystery,daniel craig,ensemble",
    ),
    (
        54,
        "Superbad",
        2007,
        "Comedy",
        "Two co-dependent high school seniors are forced to deal with separation anxiety after their plan to stage a booze-soaked party goes awry.",
        "high school,mclovin,jonah hill,friendship,party",
    ),
    (
        55,
        "The Grand Budapest Hotel",
        2014,
        "Adventure|Comedy|Drama",
        "A writer encounters the owner of an aging high-class hotel, who tells him of his early years as a lobby boy in the hotel's glorious years under an exceptional concierge.",
        "wes anderson,symmetry,quirky,concierge,pastels",
    ),
    (
        56,
        "Parasite",
        2019,
        "Comedy|Drama|Thriller",
        "Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan.",
        "bong joon ho,class struggle,korean,twist,oscar winner",
    ),
    # Universal classics / Top Rated
    (
        57,
        "The Shawshank Redemption",
        1994,
        "Drama",
        "Over the course of several years, two convicts form a friendship, seeking solace and eventual redemption through basic compassion.",
        "prison,hope,friendship,tim robbins,morgan freeman",
    ),
    (
        58,
        "Fight Club",
        1999,
        "Drama",
        "An insomniac office worker and a devil-may-care soap maker form an underground fight club that evolves into much more.",
        "brad pitt,twist,anarchism,consumerism,fincher",
    ),
    (
        59,
        "Forrest Gump",
        1994,
        "Drama|Romance",
        "The history of the United States from the 1950s to the '70s unfolds from the perspective of an Alabama man with an IQ of 75, who yearns to be reunited with his childhood sweetheart.",
        "tom hanks,run forrest run,heartwarming,historical,classic",
    ),
    (
        60,
        "The Dark Knight",
        2008,
        "Action|Crime|Drama|Thriller",
        "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice.",
        "batman,joker,heath ledger,superhero,nolan",
    ),
    (
        61,
        "Schindler's List",
        1993,
        "Biography|Drama|History",
        "In German-occupied Poland during World War II, industrialist Oskar Schindler gradually becomes concerned for his Jewish workforce after witnessing their persecution by the Nazis.",
        "holocaust,wwii,spielberg,black and white,masterpiece",
    ),
    (
        62,
        "Back to the Future",
        1985,
        "Adventure|Comedy|Sci-Fi",
        "Marty McFly, a 17-year-old high school student, is accidentally sent thirty years into the past in a time-traveling DeLorean invented by his close friend, the eccentric scientist Doc Brown.",
        "delorean,time travel,80s,michael j fox,fun",
    ),
    (
        63,
        "Gladiator",
        2000,
        "Action|Adventure|Drama",
        "A former Roman General sets out to exact vengeance against the corrupt emperor who murdered his family and sent him into slavery.",
        "rome,russell crowe,revenge,gladiator,epic",
    ),
    (
        64,
        "Whiplash",
        2014,
        "Drama|Music",
        "A promising young drummer enrolls at a cut-throat music conservatory where his dreams of greatness are mentored by an instructor who will stop at nothing to realize a student's potential.",
        "drumming,jazz,obsession,jk simmons,intensity",
    ),
    (
        65,
        "Memento",
        2000,
        "Mystery|Thriller",
        "A man with short-term memory loss attempts to track down his wife's murderer.",
        "reverse chronological,amnesia,nolan,tattoos,neo-noir",
    ),
]

# Clusters definition
CLUSTERS = {
    "scifi_fans": {
        "preferred_genres": ["Sci-Fi", "Action", "Adventure"],
        "disliked_genres": ["Romance"],
        "movie_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 60, 62],
    },
    "romance_drama_fans": {
        "preferred_genres": ["Romance", "Drama", "Music"],
        "disliked_genres": ["Horror", "Action"],
        "movie_ids": [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 57, 59, 64],
    },
    "horror_thriller_fans": {
        "preferred_genres": ["Horror", "Thriller", "Mystery"],
        "disliked_genres": ["Family", "Animation"],
        "movie_ids": [8, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 58, 65],
    },
    "animation_fantasy_fans": {
        "preferred_genres": ["Animation", "Family", "Fantasy", "Adventure"],
        "disliked_genres": ["Horror"],
        "movie_ids": [36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 62],
    },
    "crime_comedy_fans": {
        "preferred_genres": ["Crime", "Comedy", "Biography"],
        "disliked_genres": ["Fantasy"],
        "movie_ids": [47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58, 60],
    },
    "cinephiles": {
        "preferred_genres": ["Drama", "Sci-Fi", "Crime"],
        "disliked_genres": [],
        "movie_ids": [1, 2, 7, 12, 21, 23, 27, 29, 36, 47, 50, 51, 56, 57, 60, 61, 64],
    },
}

# Universal crowd-pleasers (high probability of high rating across all users)
UNIVERSAL_HITS = [50, 57, 60, 1, 36]


def generate_data(output_dir: Path, seed: int = SEED) -> tuple[int, int]:
    """Generate movies.csv and ratings.csv in output_dir.

    Args:
        output_dir: Directory where the CSV files will be written.
        seed: Random seed for reproducibility.

    Returns:
        tuple[int, int]: (number of movies, number of ratings)
    """
    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    movies_path = output_dir / "movies.csv"
    with open(movies_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["movieId", "title", "year", "genres", "description", "tags"])
        for row in MOVIES_DATA:
            writer.writerow(row)

    movies_by_id = {row[0]: row for row in MOVIES_DATA}

    # Generate 45 users distributed across clusters
    # 8 scifi, 8 romance, 8 horror, 8 animation, 8 crime, 5 cinephiles = 45 users
    users: list[dict] = []
    cluster_alloc = [
        ("scifi_fans", 8),
        ("romance_drama_fans", 8),
        ("horror_thriller_fans", 8),
        ("animation_fantasy_fans", 8),
        ("crime_comedy_fans", 8),
        ("cinephiles", 5),
    ]

    user_id = 1
    for cluster_name, count in cluster_alloc:
        for _ in range(count):
            users.append({"userId": user_id, "cluster": cluster_name})
            user_id += 1

    ratings: list[tuple[int, int, float, int]] = []
    base_timestamp = 1609459200  # 2021-01-01 00:00:00 UTC

    for user in users:
        u_id = user["userId"]
        cluster_info = CLUSTERS[user["cluster"]]
        preferred_mids = set(cluster_info["movie_ids"])
        pref_genres = set(cluster_info["preferred_genres"])
        disliked_genres = set(cluster_info["disliked_genres"])

        # Decide how many movies this user rates (between 25 and 35)
        num_ratings = random.randint(25, 35)

        # Candidate pool: preferred movies get weight 5, universal gets weight 4, others get weight 1
        rated_movies: set[int] = set()

        # Always rate some preferred movies
        shuffled_preferred = list(preferred_mids)
        random.shuffle(shuffled_preferred)
        k_pref = min(len(shuffled_preferred), 10)
        max_pref = min(len(shuffled_preferred), 18)
        sample_count = random.randint(min(k_pref, max_pref), max_pref)
        for mid in shuffled_preferred[:sample_count]:
            rated_movies.add(mid)

        # Rate some universal hits
        for mid in UNIVERSAL_HITS:
            if random.random() < 0.75:
                rated_movies.add(mid)

        # Fill remaining with general movies
        all_ids = list(movies_by_id.keys())
        random.shuffle(all_ids)
        for mid in all_ids:
            if len(rated_movies) >= num_ratings:
                break
            rated_movies.add(mid)

        # Assign ratings
        for mid in rated_movies:
            movie = movies_by_id[mid]
            genres = set(movie[3].split("|"))

            # Determine base score based on alignment
            if mid in preferred_mids or genres.intersection(pref_genres):
                # Strong affinity: mostly 4.0 - 5.0
                rating_val = random.choices(
                    [3.5, 4.0, 4.5, 5.0],
                    weights=[0.1, 0.3, 0.35, 0.25],
                    k=1,
                )[0]
            elif genres.intersection(disliked_genres):
                # Disliked affinity: mostly 1.0 - 2.5
                rating_val = random.choices(
                    [1.0, 1.5, 2.0, 2.5, 3.0],
                    weights=[0.25, 0.3, 0.25, 0.15, 0.05],
                    k=1,
                )[0]
            else:
                # Neutral: 2.5 - 4.0
                rating_val = random.choices(
                    [2.0, 2.5, 3.0, 3.5, 4.0],
                    weights=[0.1, 0.25, 0.35, 0.2, 0.1],
                    k=1,
                )[0]

            # Universal hits boost
            if mid in UNIVERSAL_HITS and rating_val < 3.5:
                rating_val = min(5.0, rating_val + 1.0)

            timestamp = base_timestamp + random.randint(0, 31536000)
            ratings.append((u_id, mid, rating_val, timestamp))

    ratings_path = output_dir / "ratings.csv"
    with open(ratings_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["userId", "movieId", "rating", "timestamp"])
        for r in ratings:
            writer.writerow(r)

    return len(MOVIES_DATA), len(ratings)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data"
    movies_count, ratings_count = generate_data(out)
    print(f"Generated {movies_count} movies and {ratings_count} ratings in {out}")
