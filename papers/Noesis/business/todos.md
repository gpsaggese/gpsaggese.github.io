### [ ] Review slides

- papers/Noesis/business/vc_pitch.slides.md

### [ ] Fix errors and fill placeholders in the Google deck

- **Type**: bug
- **Importance**: high
- **Fix complexity**: low
- **Ready**: yes
- **Description**:
  - Typos, a copy-paste bug and unfilled placeholders are visible in the deck
- **Solution**:
  - [ ] Slide 4: "Coinbase x420" -> "x402"
  - [ ] Slide 6: "Clear" bullet copies "Bid"; show the cleared price per tier
  - [ ] Slide 2: "indicative capability" -> "indicative of capability"; fix the
        double space in "Token  price"
  - [ ] Slide 5: `<TBD @ GP>` (SOM)
  - [ ] Slide 8: `<fee>%`
  - [ ] Slide 9: `<M1>`, `<M2>`, `<N_BUYERS>`, `<N_SELLERS>`, `<GMV>`

### [ ] Write the Business Model slide (slide 7 is empty)

- **Type**: feature
- **Importance**: high
- **Fix complexity**: medium
- **Ready**: no
- **Description**:
  - The slide has only a title; investors cannot see how Noesis makes money
- **Solution**:
  - Decide the take rate (`<fee>%` vs OpenRouter 5.5%) and any seller fee
  - One worked example: buyer pays $X, seller gets $Y, Noesis keeps Z%
  - Model after Airbnb: one plain number, no extra mechanics

### [ ] Fix the market sizing logic (slide 5)

- **Type**: improvement
- **Importance**: high
- **Fix complexity**: medium
- **Ready**: no
- **Description**:
  - Beachhead (AI-native teams) is nested in a Global 2000 SAM, but they are
    mostly not Global 2000 firms; TAM $5.2B is not tied to the $37B on slide 4
  - Two thirds of the slide is empty
- **Solution**:
  - Show the math: spend x take rate = revenue pool, for TAM, SAM and SOM
  - Redefine SAM around AI-native teams; fill SOM; use the empty space for a chart

### [ ] Add Traction, Team and Ask slides

- **Type**: feature
- **Importance**: high
- **Fix complexity**: medium
- **Ready**: no
- **Description**:
  - No proof the product works, no people, no funding ask
- **Solution**:
  - Traction: prototype, prober/monitor results (`research/Noesis`), design
    partners, letters of intent, or a price/quality benchmark
  - Team: why these founders (cf. Front, Stytch: founder-market fit)
  - Ask: amount, use of funds, milestones it buys

### [ ] Reorder the slides

- **Type**: improvement
- **Importance**: medium
- **Fix complexity**: low
- **Ready**: yes
- **Description**:
  - Why Now sits after Solution; Product is separated from Solution by Market
- **Solution**:
  - Title, Problem, Why Now, Solution, Product, Traction, Market, Business Model,
    GTM, Competition, Team, Ask

### [ ] Sharpen Title, Problem, Solution and Why Now (slides 1-4)

- **Type**: improvement
- **Importance**: medium
- **Fix complexity**: low
- **Ready**: yes
- **Description**:
  - "AI Tokens" reads as crypto; Problem has no hard number; "only exchange" is
    unprovable; "parts proven" says others own the pieces
- **Solution**:
  - [ ] Title: "The Exchange for AI Inference"
  - [ ] Problem: add one number (price/latency spread, same model across
        providers); reword "Only a few providers post..."
  - [ ] Solution: replace "future of compute" (slide 2 says buyers should not pay
        for compute); say "first" or drop "only"
  - [ ] Why Now: write dates as "Sep 2025" / "Aug 2026"; cite $37B and 76%
        (looks like Menlo Ventures 2025; refresh if a 2026 report exists)
  - [ ] Why Now: replace "parts proven" with a real trigger; split the slide into
        Why Now and Why Us; add the team to Why Us

### [ ] De-duplicate Solution and Product; define a capability tier

- **Type**: improvement
- **Importance**: medium
- **Fix complexity**: medium
- **Ready**: no
- **Description**:
  - Slides 3 and 6 repeat the same headline and three points; "tier" is never
    defined although it is the grading standard of the exchange
- **Solution**:
  - Product: one end-to-end example with real numbers; bigger diagram; drop the
    color-legend caption and the "Noesis Server" jargon
  - Define a tier: which benchmark bar, who sets it, how it is updated

### [ ] Strengthen the Competitive Positioning slide (slide 8)

- **Type**: improvement
- **Importance**: medium
- **Fix complexity**: medium
- **Ready**: no
- **Description**:
  - "Lower reputation" looks weaker than Akash "Partial" or Bittensor "Lower
    rewards"; some competitor cells may be wrong
- **Solution**:
  - Consider refunds or credits as the shortfall penalty, or explain why not
  - Verify OpenRouter "Uptime only" (it also reports latency and throughput)
  - Verify Vast.ai as an "auction on GPU-hours"
  - Compete on named metrics, as Protecto does (99.9% detection)

### [ ] Tighten the Go-To-Market slide (slide 9)

- **Type**: improvement
- **Importance**: medium
- **Fix complexity**: medium
- **Ready**: no
- **Description**:
  - Text timeline and diagram duplicate each other and disagree ("gateway trial"
    vs "fulfillment trial"; "on-chain rail" only in the diagram)
- **Solution**:
  - Keep one of the two; explain or drop "on-chain rail"
  - Label Together AI, Fireworks AI, Groq as targets unless signed
  - Say how the first sellers and buyers arrive (cf. Twine: supply first)

### [ ] Prepare answers to the likely investor questions

- **Type**: improvement
- **Importance**: medium
- **Fix complexity**: medium
- **Ready**: no
- **Description**:
  - The deck raises questions it does not answer
- **Solution**:
  - Add a Q&A or appendix slide, or speaker notes, covering
    - How does a periodic auction serve a real-time API call?
    - How is capability checked on each request, and at what cost? (slide 3 says
      every request; slide 4 says a statistical test)
    - Do seller terms allow the opt-in distillation corpus?

### [ ] Visual polish of the deck

- **Type**: cosmetic
- **Importance**: low
- **Fix complexity**: low
- **Ready**: yes
- **Description**:
  - Large logo on every slide; small body text on slide 4; mixed fonts between
    text and LaTeX-style diagrams
- **Solution**:
  - Shrink the logo, raise the minimum font size, add contact info on the title

# DONE

### [x] Update slides

- Read
  - https://docs.google.com/presentation/d/1Ys50Ioywpt4Xeoe77bGiNp73UC8yUOjKTjUebRBDZ6c/edit?slide=id.p#slide=id.p
  - papers/Noesis/business/paper.slides.md
  - papers/Noesis/*.tex

- Run the skill helpers_root/.claude/skills/vc_pitch.write_slides/SKILL.md to
  generate papers/Noesis/business/vc_pitch.slides.md
