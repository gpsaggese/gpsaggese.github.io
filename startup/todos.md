### [ ] Speed up from_gdoc.py

startup/sync_startup_SOPs.sh

... 17:40:23 - WARN  hgoogle_docs_api.py export_tab:284                     Too many requests: retry 1/10 in 2 secs
... 17:40:26 - WARN  hgoogle_docs_api.py export_tab:284                     Too many requests: retry 2/10 in 4 secs
... 17:40:31 - INFO  from_gdoc.py _save_tab:629                             Saved tab 't.uxdx3q6l6cty' to 'startup/sops/tmp.sync_gdoc.startup_SOPs/startup_SOPs.5.How to send draf

### [ ] Fix

to_github.py -i /.claude/skills/asana.update_from_email/SKILL.md

```
  File "/Users/saggese/src/umd_classes1/helpers_root/dev_scripts_helpers/github/to_github.py", line 104, in _get_github_url
    hdbg.dfatal(
    ~~~~~~~~~~~^
        "File path is not within git repository:",
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        file_path,
        ^^^^^^^^^^
    )
    ^
  File "/Users/saggese/src/umd_classes1/helpers_root/helpers/hdbg.py", line 84, in dfatal
    raise assertion_type(ret)
          ~~~~~~~~~~~~~~^^^^^
TypeError: 'str' object is not callable
```

### [ ] Use the index on 2-3 digits

"startup/sops/startup_SOPs.0.How to send TODO email.md"

->

"startup/sops/startup_SOPs.00.How to send TODO email.md"

### [ ] --upload should not need --no_confirm

sync_startup_SOPs.sh --action "upload" --no_confirm
