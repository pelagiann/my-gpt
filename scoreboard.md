# Scoreboard

| Date | Run | Params | Steps | Train loss | Val loss | Notes |
|---|---|---|---|---|---|---|
| 2026-12-22 | bigram | 16.8M | 3,000 | 3.566 | 3.568 | baseline: next token from current token only |
| 2026-12-22 | average-only | 1.1M | 3,000 | 5.500 | 5.493 | uniform causal average, no Q/K/V |
| 2026-12-22 | 1-head attention | 1.1M | 3,000 | 3.359 | 3.367 | one causal self-attention head, C=128 |
| 2026-12-22 | GPT 4L-4H-128 | 1.3M | 3,000 | 2.060 | 2.066 | 4 blocks, 4 heads, C=128, pre-LN, weight tying |
| 2026-12-23 | GPT 6L-6H-384 | 12.3M | 30,000 | 1.287 | 1.308 | 492M tokens, warmup+cosine, bf16, clip 1.0 |
| 2026-12-23 | GPT 6L-6H-384 (gpt_6L_384_epoch) | 12.3M | 33,732 | 1.287 | 1.289 | 553M tokens, warmup+cosine, bf16, clip 1.0, shuffled batches, compiled |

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

### GPT 4L-4H-128
- 'Once upon a time, there was a small bird. The bird had a question. It asked the big bear why cool lin better. The bird did not know what to do.\nSee why the grumpy bird said "Why don\'t you understand how big One day, can you like my question. Deby knew'
- 'Lily wanted to play with Lily by herself. She said, "No, I don\'t like our things. It\'s too long. I don\'t know it was good."\nLily did not listen. She thought maybe it was fun. She said, "Let\'s play together. It\'s too. I know'
- 'The dog was very hungry and took the case inside. She told him that they would remember what his mom would be able to pet it and put his toys away all over his pockets. After every day, her pocket was asleep.'
- 'One day, Tom found a batter under the sea. He was so excited and excited. \nTom took his batteral! He took it into the yacht and showed it to his friends. Everyone saw him and could do things for him. Tom was surprised but he was also in the water. He told the batterer and'
- '"Can I play too?" asked Tom.\n"No, I like my puppy, but I don\'t like it. It is my owner of the house. They are naughty and mean Tom and a cow. They are for you." Tom and Anna hug the lady. They hug the lady and gave them a hug. They made'

### GPT 6L-6H-384
- 'Once upon a time, there was a small squash. The small squash was very original. It lived in a big garden with other plants. The small squash was not like the other plants. It was big and it loved to do the work.\nOne day, a little boy came to the garden. He saw the small squash and wanted to play with it. The small squash was happy and said, "No, I want to do the work." The little boy was not nice. He took the small squash from the small cactus and rolled it away.\nThe small squash could not do the work. It was sad'
- 'Lily wanted to try the taste of the menu. She said, "Please, mom, can I take a little sip of this food?" Her mom smiled and said, "Yes, you can, you can take a little bite."\nLily gave the kid her favorite food to taste. After she finished the food, she felt much better. Then, she ate some of the food and felt happy. She played with her toys and had a great day.'
- "The dog was very guilty when he thought about Tom's bossy cat. He knew he should not play with Tom for one day, and he wished he could be his friend again. Tom was a good cat, but he learned that it was better to enjoy what others have than listening to them."
- 'One day, Tom found a big rag in the park. It was a new toy car, and he played with it all day. He said to Lily, "Look at my new toy car! It\'s so pretty!" Lily was very happy and wanted to play with the car too.\nTim\'s mom said, "You can play with the rag tonight." Tim thought it was a good idea, so he decided to play with the rag. They played with the red car, pushing it around, andushed its legs. They had a lot of fun.\nAt the end of the day, Tim\'s'
- '"Can I play too?" asked Sue. Tim said, "Yes, come in!" They played with toys and had lots of fun. The moral of the story is to always share and be kind to everyone.'

### GPT 6L-6H-384 (gpt_6L_384_epoch)
- "Once upon a time, there was a poor bird. The bird had a nest in a big tree. The bird was very happy in the nest.\nOne day, the bird saw aSee in a tree. The bird went to look at the tree. One day, the bird saw a big rock. The bird wanted to go near the rock.\nThe bird got closer to the rock. As it got closer, the bird felt something soft on the tree. It was a big cat! The cat was eating the bird's nest. The bird was safe. The bird could not get the nest. The poor bird"
- 'Lily wanted to try the jewelry too, but her mom said no. The store man smiled and gave it to Lily. He said that the jewelry was a fake necklace, just for her too! Lily felt silly but she waited.\nWhen they went back home, Tim took the fake necklace and ran away. Lily was very sad and cried. She did not get any more things that day.'
- 'The dog was very funny. The man said "hello" to the dog. He wanted to attach the bird to him, so he asked his wife to come over. Tom and the cow became good friends. They played and had fun every day.\nBut then the man saw something else. He saw a big, hairy bird. The bird was stuck in a tree. The man and the cow tried to help the bird. They worked together, and the cat kept shouting. Finally, they did it! The man, the cow, and the hairy duck were very happy. They knew that they had helped'
- 'One day, Tom found a big pile of coal hidden under his bed. He was so happy and thought the coal perfectly. Tom decided to call his friend, Sam, to watch him.\nSam came over and asked, "What are you doing, Tom?" Tom said, "I am using this coal to make a big heart on our adventure tonight." Sam thought it was a good idea and decided to come with him.\nAs the sun went down, Tom and Sam started their journey together, and they had a great time. They were so excited to find fun things to do together. And from that'
- '"Can I play too?" asked Sue. Tim said, "Yes, let\'s play together!" They both started to surf the water. The water was delicate and soft. They took turns and had a fun time.\nAfter a while, they were tired but happy. They had fun surfing guessing together. Tim said, "I like helping you, Sue." Sue smiled and said, "I like helping you, Tim." They went home together, excited for the next time they would surf again.'
