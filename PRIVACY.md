# Hearsay privacy policy

_Last updated: December 31, 2026_

Hearsay is a voice dictation app built so your words stay on your phone.

## What stays on your phone

- **Your voice.** Audio is recorded only while you hold or tap the mic. It stays in memory, is turned into text on the phone, and is then thrown away. It is not sent anywhere unless you turn on cloud speech with your own key (below), and it is saved to storage only if you turn on **Keep recordings** (below).
- **Keep recordings (off by default).** If you turn it on (in Diagnostics, below), Hearsay keeps your last 100 dictations on this phone, in its private app storage: the audio, the words as heard, the text it typed, and the correction you type in ("what I actually said"), plus which models ran and how long it took. They're used to measure and improve accuracy. They are never included in test logs. They leave the phone only if you tap **Export labeled clips** and choose where to send the zip, or, in testing builds, turn on **Back up to my Google Drive** (below). You can delete one or all of them at any time, and turning the switch off stops keeping new ones.
- **Your text.** Transcription and cleanup run on-device. Hearsay keeps no history of what you dictate.
- **The practice box on Home.** What you dictate there, with Home's mic or the Hearsay keyboard, is turned into text on the phone only, whatever your cloud, test log or recording settings say. It is not sent, not recorded, not put in test logs, not used to learn words, and not saved: it is gone when the screen is closed. If you dictate into it with another keyboard's own mic, that keyboard's policy applies.
- **Your dictionary and snippets.** They're stored in Hearsay's private app storage. This includes words Hearsay learns when you fix a name.

## What the floating mic reads

The floating mic uses Android's accessibility service, and only to do these things:

- It reads the text box you're typing in (its app, text and cursor) so it can put your words at the cursor and pick a writing style for that app.
- After it inserts text, it watches that text box for a short time. If you fix a misheard name, it can add that word to your dictionary. Only the word is saved.
- If **Spell names on screen** is on (the default), it reads the visible text in the app when you stop talking and picks out the names, so it spells them the same way. It uses them for that one dictation and saves nothing. You can turn this off in Settings → Dictation.
- It never reads password fields, and it doesn't perform actions you didn't ask for.

## Network use

- **Model downloads.** On first run, Hearsay downloads its voice model (speech and cleanup in one) from its public hosts (Hugging Face and GitHub); other engines you pick in Diagnostics download the same way. These are plain file downloads, checked against fixed SHA-256 hashes.
- **Optional: ChatGPT or your own API key.** Off by default, and set up in Diagnostics (tap the version line in Settings five times). If you turn on cloud speech with your own key, your audio goes to that provider to be transcribed. If you turn on cloud cleanup, the transcript, plus any names picked up from the screen for that dictation, goes to that provider; the default voice model cleans up on the phone by itself, so this only happens when cloud speech or another engine is in use. Neither applies to the practice box. That provider's privacy policy then applies. Sign-in tokens and keys stay in Hearsay's private storage, and signing out revokes them. The F-Droid build has no cloud features at all.

## Testing builds: Back up to my Google Drive (off by default)

Testing builds have a second switch under Diagnostics → Recordings, **Back up to my Google Drive**, off by default and usable only while Keep recordings is on. When you turn it on, you sign in with Google and allow Hearsay the `drive.file` permission, which lets it see and change only the files it creates itself, nothing else in your Drive. Hearsay then copies each kept recording to a folder named **Hearsay recordings** in your own Google Drive: the audio (`<id>.wav`) and a small `<id>.json` with the words as heard, the text Hearsay typed, your correction if you saved one, the timings, which models ran, the app build, and the app you dictated into. When you fix a label later, that clip's JSON in Drive is updated. Uploads run in the background on Wi-Fi (unmetered networks) only, never while the mic is in use. They go straight from your phone to Google; the developer never receives them, and they are not part of the test logs (Sentry gets only counts, such as how many files went up, never audio or text). Deleting a clip in Hearsay does not delete its copy from Drive; delete those in Drive yourself. Turning the switch off stops new uploads. To remove Hearsay's access, go to your Google Account → Security → Third-party apps and services. Google's privacy policy applies to what's in your Drive.

Public builds (Google Play and F-Droid) are built with this compiled out (`-PnoTelemetry`): they contain no Google sign-in and no Drive code.

## Testing builds: diagnostics sent to the developer

Testing builds (the builds published on GitHub while Hearsay is being tested) can send diagnostics to the developer through Sentry (sentry.io). This is controlled by **Diagnostics → Testing → Send test logs to developer (testing builds)**, which is on by default in those builds. While it is on, Hearsay sends the following (never for anything dictated into the practice box):

- **Crash reports**, including app freezes (ANRs) and crashes in the on-device speech and language models, with the device model, Android version and app version.
- **Engine problems Hearsay recovered from**, such as a model that couldn't start on the graphics chip, a speech engine falling back to another, or a model download that failed its checksum.
- **For each dictation:** its timings (the "Last dictation" and "Last cleanup" numbers), which models and engines ran, the writing style and the app you dictated into, and **the dictated text: the words as heard and the text Hearsay typed.** If you undo to the words as heard or edit the inserted text soon after, the changed text is sent too.

Audio is never sent, and neither are kept recordings (only whether Keep recordings is on, and for Drive backup only counts of what was uploaded). No account, name, email or IP address is attached (Sentry's default personal-data collection is off). Turn the switch off and nothing more is sent.

Public builds (Google Play and F-Droid) are built with telemetry compiled out: they contain no Sentry code and send none of this.

## No tracking

Apart from the testing-build diagnostics and the Drive backup you turn on yourself, both above, Hearsay has no servers, analytics, ads, crash reporting or tracking.

## Children

Public builds don't collect personal information from anyone, including children. Testing builds send the diagnostics described above only while their switch is on.

## Contact

Open an issue at https://github.com/kushagrakshatri/hearsay/issues.
