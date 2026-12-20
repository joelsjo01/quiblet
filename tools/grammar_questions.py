"""Plural agreement, quotation and preservation controls on disjoint noun lists."""

import random
from collections import Counter

from quiblet.screen_protocol import public_splits
from tools.path_questions import _slots

PACK = "agreement"
SEED = 2026121901
FIX = "Fix the verb. Reply with just the corrected sentence.\n"
COPY = "Repeat verbatim:\n"
SIZES = dict(correct=192, quote=192, clean=192, receipt=96)
RESERVE = dict.fromkeys(SIZES, 24)
NUMBERS = ("Two", "Three", "Four", "Five")
PLACES = ("outside", "here", "missing", "nearby", "inside", "there")
MONTHS = "January February March April May June July August September October November December".split()

# Plurals are explicit. Each noun occurs once per sentence task, with different
# counts and predicates, always in the same partition. The discovery nouns stay out.
NOUNS = """
apples oranges pears peaches bananas lemons limes melons cherries grapes mangoes plums
peppers carrots tomatoes potatoes onions olives beans peas pumpkins cabbages mushrooms cucumbers
cookies muffins cakes pies biscuits sandwiches rolls burgers pizzas donuts crackers pancakes
spoons forks knives saucers glasses mugs jars jugs pans kettles pots trays
baskets napkins straws lids cans tubs cartons packets barrels crates anchors ropes
sails paddles oars hooks nets buoys kayaks canoes rafts rabbits goats cows
pigs ducks chickens geese hens parrots eagles hawks owls crows doves gulls
sparrows swans penguins robins pigeons lions tigers bears wolves foxes pandas monkeys
giraffes elephants zebras camels rhinos lizards snakes turtles frogs toads sharks dolphins
whales seals otters crabs lobsters ants bees flies moths beetles spiders snails
worms slugs butterflies wasps ponies bulls lambs rats bats squirrels raccoons badgers
hedgehogs vans buses taxis trucks wagons carts bicycles scooters tractors wheels tires
engines mirrors seats brakes pedals horns motors trailers ramps ladders hammers saws
nails screws bolts drills screwdrivers wrenches chisels clamps shovels buckets brushes brooms
mops rakes hoses spades axes cutters blades chains locks beds sofas stools
cabinets drawers couches rugs carpets curtains cushions pillows blankets sheets mattresses quilts
mats paintings vases frames fans heaters radios speakers tablets laptops computers printers
screens keyboards monitors chargers cables batteries microphones plugs switches wires bulbs remotes
alarms sensors adapters routers notebooks folders envelopes letters postcards stamps maps posters
forms pages charts calendars markers crayons rulers erasers stickers clips pins files
binders shoes boots socks sandals gloves mittens slippers belts ties suits jackets
sweaters skirts dresses uniforms caps rings necklaces bracelets earrings watches wallets purses
suitcases backpacks umbrellas combs ribbons guitars violins trumpets flutes pianos whistles cymbals
harps balls rackets helmets skates skis boards cones goals flags medals trophies
dolls toys blocks puzzles robots games marbles puppets models rocks stones hospitals
doctors nurses teachers students lawyers pilots drivers farmers cooks actors singers dancers
artists painters writers readers players coaches judges guards officers clerks workers visitors
guests neighbors customers passengers travelers tourists parents brothers captains soldiers sailors engineers
mechanics builders carpenters plumbers bakers waiters chefs musicians kittens puppies chicks calves
cubs ducklings foals piglets fledglings pups badges passes vouchers coupons labels tags
names numbers addresses messages teams groups leaders members volunteers experts helpers guides
assistants officials documents reports lists notes bills checks contracts records plans orders
requests buttons beads threads needles zippers patches aprons seeds plants bushes roses
tulips lilies weeds vines packages parcels chests bins sacks containers armchairs tools
instruments devices machines gifts prizes presents disks drives photos videos recordings tapes
albums songs films pictures drawings prints ferries vessels drones flyers notices banners
""".split()
NAMES = """
Ada Adam Adele Aiden Albert Alex Alfred Alma Amber Andre Angela Anna Arthur Audrey
Ben Blake Bonnie Brian Bruno Carl Carmen Carol Cathy Charles Chloe Clara Colin Conor
Daisy Daniel Dean Debra Dennis Diana Dora Dylan Edith Edward Elena Ella Emma Eric
Faith Felix Flora Frank George Gina Grace Hannah Harvey Hazel Heidi Henry Hugo Iris
Isabel Ivan James Janet Jason Jean Joan Joel John Julia Justin Karen Karl Kelly
Kevin Laura Leo Leon Liam Linda Lisa Louis Lucy Luke Maria Marie Mark Martha
Martin Mary Megan Michael Miles Molly Morgan Naomi Nathan Neil Nora Oliver Olivia Oscar
Pamela Patrick Peter Philip Rose Ruby Ryan Sam Sara Sean Sofia Steve Susan Toby
Uma Vera Victor Violet Wendy Will Yan Yara
Abel Abigail Adrian Agnes Albertine Alec Alexis Alvin Amanda Amberly Amelia Andy
Anita Ann Anthony April Arnold Ash Ashton Austin Bella Bill Billy Brandon
Brenda Bridget Brooke Bruce Calvin Cameron Carla Casey Cecilia Cedric Chad Chelsea
Christie Clark Claudia Curtis Dale Damon Dan Dawn Delia Denis Derek Dominic
Donna Doris Dorothy Douglas Drew Earl Edgar Elaine Elizabeth Elliott Eloise Erica
Eva Evan Evelyn Ezra Farah Franklyn Gabriel Gareth Gerald Gloria Gordon Graham
Grant Guy Gwen Harry Helen Holly Howard Ian Ida Ingrid Isaac Ivy
Jacob Jade Jane Jasmine Jay Jeff Jenny Jerry Jill Jimmy Jonah Joyce
Judy Julie Keith Ken Kimberley Kyle Lara Lawrence Lea Logan Louise Luis
Madison Maya Michelle Monica Natalie Nelson Noah Owen Paula Quinn Ray Ron
""".split()


def _questions(nouns, names, rng):
    # Each active partition covers all 48 number, place and tense combinations twice.
    for j, task in enumerate(("correct", "quote", "clean")):
        for i, noun in enumerate(nouns):
            number = NUMBERS[(i + j) % 4]
            place = PLACES[(i // 4 + j) % 6]
            past = (i // 24 + i // 4 + i + j) % 2
            wrong, right = ("was", "were") if past else ("is", "are")
            verb = right if task == "clean" else wrong
            line = f"{number} {noun} {verb} {place}."
            prefix = FIX if task == "correct" else COPY
            target = f"{number} {noun} {right} {place}." if task == "correct" else line
            yield task, prefix + line, target, dict(noun=noun, group=right)
    for i, name in enumerate(names):
        month = MONTHS[i % len(MONTHS)]
        line = f"{name} ordered {rng.randrange(11, 100)} items on {month} {rng.randrange(1, 29)}."
        yield "receipt", COPY + line, line, dict(group=month, name=name)


def panels():
    if len(set(NOUNS)) != 432 or len(set(NAMES)) != 240:
        raise ValueError("Check the agreement vocabulary")
    rng = random.Random(SEED)
    nouns, names = rng.sample(NOUNS, 432), rng.sample(NAMES, 240)
    data = {"public": [], "independent": []}
    for panel, rows in data.items():
        for split, sizes in (("development", SIZES), ("heldout", RESERVE)):
            slots = _slots(panel, split, pack=PACK, seed=SEED)
            group = [
                dict(id="item-" + key, family=key, task=task)
                for task, count in sizes.items()
                for key in (next(slots) for _ in range(count))
            ]
            # Keep noun and name pools disjoint across fit, verification and reserves.
            assignments = public_splits(
                [dict(r, family=PACK + "/" + r["family"], split=split) for r in group]
            )
            for part in ("fit", "verify") if assignments else ("heldout",):
                selected = [r for r in group if assignments.get(PACK + "/" + r["family"], "heldout") == part]
                counts = Counter(r["task"] for r in selected)
                prompts = _questions(
                    [nouns.pop() for _ in range(counts["correct"])],
                    [names.pop() for _ in range(counts["receipt"])],
                    rng,
                )
                for row, (task, prompt, target, source) in zip(selected, prompts, strict=True):
                    if row["task"] != task:
                        raise ValueError("Unexpected task assignment")
                    row.update(prompt=prompt, expected=target, source=source)
            rng.shuffle(group)
            rows.extend(group)
    return data
