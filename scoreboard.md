# Scoreboard

| Date | Run | Params | Steps | Train loss | Val loss | Notes |
|---|---|---|---|---|---|---|
| 2026-12-22 | bigram | 16.8M | 3,000 | 3.566 | 3.568 | baseline: next token from current token only |
| 2026-12-22 | average-only | 1.1M | 3,000 | 5.500 | 5.493 | uniform causal average, no Q/K/V |
| 2026-12-22 | 1-head attention | 1.1M | 3,000 | 3.359 | 3.367 | one causal self-attention head, C=128 |

## Samples

### bigram
- 'Once upon a time, they had to think about being so excited and took a big party. Spot. They are coolaught melon began to him treats were very emer had fun shapes.See you are friends.\nA grown-a," said. She saw a time, but the big ocean.\nAt the key'
- 'Lily wanted to write "Thank you anymore! Dizzyought over and made fun shape destroung on, feeling very fast that spid giant was friends at school. She unlocked impatient because she asked, Ben remembering. cactus crane returned to talk to get somewhere else could not know the stage and it was happy'
- 'The dog was very loud and dad made his mom saw her toy fork.'
- 'One day, Tom found a cone melts. He knew the rainbow in and walked in the village, heard his mom said. He ordered, "This is slow betw! \nHis mom, "What do things for others in a little cat onionTom and boy named Tom. Maybe we can learn to tell us'
- '"Can I play too?" asked, sofly returned home and the shore Luna, "I will help others when making it come off his \nSo they sat on, because it Tom and catch a special glow Jo went away, and used his slowed. She made her the animals.\n"Are you help his mum'

### average-only
- 'Once upon a time, there a was was a little boy named old. loved big where in tree big bear. cool tree andBe tree so treats in\n day. had yard went.See parkThen and. to " He the sl tree\n tree tree One tree " was would the wantedCan!",At his It'
- 'Lily wanted to play too too. to go it\n go go and fast fun and withung build,. big and untilIt Lily the friends big they the and map said a the else their at Ben They thought. cactus crane rolled. " friends He, the flame could home the the too and. run slide'
- 'The dog was very and the happy sad thanked friends to.'
- 'One day, Tom found a the box girl.. He the on in box walked but on\n box heard and " a! t red door, was wantedI see bet cake see and happened and saw, and could do, asked insideted a one\'s onionTom curious boy in the.. Tom Spot the very itA'
- '"Can I play too?" asked askedOkay said have?" "YesYes,\n,.,, "Yes am IYes course!",Let.", " satYes,,\n Tom I a a I\'s are R, please can can! wasSo. don the and the listen IAfter." a. you\n made'

### 1-head attention
- 'Once upon a time, there was a small bird. The bird was shining, and hurt. The big bear wanted to play and began to him treats were very wet. The was sad.'
- 'Lily wanted to be like the big tree! Dizzy would go and be fun and friends went on, feeling always clapped until reached out of friends at school.\nLater, a book. A girl named Lily thought that cactus came and he could have?" Sueie asks. "I need this puzzle. She welc'
- 'The dog was very loud and bigger. She laughed and forgot about the road by it\'s.\nTim jumped into the sea and looked and were playing in the water over. They make it."\nBob clapped hands and walked by his toy. He was warm and started to succeed down to be high here." He'
- 'One day, Tom found a batteries, and warm blanket and growled and walked in the village walked, and filled a special tuna together. They wanted to see it with my wheels and warm and talk and could do things for others. Tim and Tom each other digging the round. They told the party it was'
- '"Can I play too?" asked, if then he said Tom.\nThey saw a big, sharp!" Tom said. She shouted "Jane, I willaches Gsp,ah Tom and catch a few adventure are sweet tight, and you can help write. Why did her mom listen.\n" is scared you can made'
