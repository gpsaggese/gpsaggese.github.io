# Sheet: bare_except

Each item is a piece of Python code from the standard library. The line marked with >> breaks this rule:
A bare `except:` clause (an `except` with no exception type) is not allowed.

In some items the violation is real: the code is as released in the standard library. In the others, a program added the violation to clean code. About half of the items are of each kind. Label each item "added" or "real".

## E8253

```python
   # so we ensure that isn't the case
   if not (prefixlen_str.isascii() and prefixlen_str.isdigit()):
       cls._report_invalid_netmask(prefixlen_str)
   try:
       prefixlen = int(prefixlen_str)
>> except:
       cls._report_invalid_netmask(prefixlen_str)
   if not (0 <= prefixlen <= cls.max_prefixlen):
       cls._report_invalid_netmask(prefixlen_str)
```

## E9541

```python
           append_history_file()
       except (FileNotFoundError, PermissionError, OSError) as e:
           warnings.warn(f"failed to open the history file for writing: {e}")

       input_n += 1
   except KeyboardInterrupt:
       r = _get_reader()
       r.cmpltn_reset()
       if r.input_trans is r.isearch_trans:
           r.do_cmd(("isearch-end", [""]))
       r.pos = len(r.get_unicode())
       r.invalidate_full()
       r.refresh()
       console.write("\nKeyboardInterrupt\n")
       console.resetbuffer()
   except MemoryError:
       console.write("\nMemoryError\n")
       console.resetbuffer()
   except SystemExit:
       raise
>> except:
       console.showtraceback()
       console.resetbuffer()
   if show_ref_count:
       console.write(
```

## E5267

```python
   try:
       from collections import namedtuple as _namedtuple
       try:
           DecimalTuple = _namedtuple('DecimalTuple', 'sign digits exponent', module='decimal')
       except Exception:
           pass
>> except:
       try:
           DecimalTuple = lambda *args: args
       except Exception:
           pass
```

## E2020

```python
   def testPartExecutor(self, test_case, subTest=False):
       old_success = self.success
       self.success = True
       try:
           yield
       except KeyboardInterrupt:
           raise
       except SkipTest as e:
           self.success = False
           _addSkip(self.result, test_case, str(e))
       except _ShouldStop:
           pass
>>     except:
           exc_info = sys.exc_info()
           if self.expecting_failure:
               self.expectedFailure = exc_info
           else:
               self.success = False
               if subTest:
                   self.result.addSubTest(test_case.test_case, test_case, exc_info)
               else:
                   _addError(self.result, test_case, exc_info)
           # explicitly break a reference cycle:
           # exc_info -> frame -> exc_info
           exc_info = None
       else:
           if subTest and self.success:
```

## E9989

```python
   if isinstance(f, (bytes, str, os.PathLike)):
       f = builtins.open(f, 'wb')
       self._i_opened_the_file = f
   try:
       self.initfp(f)
>> except:
       if self._i_opened_the_file:
           f.close()
       raise
```

## E1230

```python
   """Normalize path, eliminating double slashes, etc."""
   path = os.fspath(path)
   if isinstance(path, bytes):
       try:
           sep = b'/'
>>     except:
           pass
       dot = b'.'
       dotdot = b'..'
```

## E2528

```python
   def prepare(self) -> None:
       super().prepare()
       try:
           self.transient_history = {}
           if self.next_history is not None and self.next_history < len(self.history):
               self.historyi = self.next_history
               self.buffer[:] = list(self.history[self.next_history])
               self.pos = len(self.buffer)
               self.transient_history[len(self.history)] = ""
           else:
               self.historyi = len(self.history)
           self.next_history = None
>>     except:
           self.restore()
           raise
```

## E7534

```python
       return None, False
   # if the test file matches, load it
   name = self._get_name_from_path(full_path)
   try:
       module = self._get_module_from_name(name)
   except case.SkipTest as e:
       return _make_skipped_test(name, e, self.suiteClass), False
>> except:
       error_case, error_message = \
           _make_failed_import_test(name, self.suiteClass)
       self.errors.append(error_message)
       return error_case, False
   else:
       mod_file = os.path.abspath(
```

## E1018

```python
   If you override this in a subclass, it should not return -- it
   should either exit or raise an exception.
   """
   try:
       self.print_usage(sys.stderr)
>> except:
       pass
   self.exit(2, "%s: error: %s\n" % (self.get_prog_name(), msg))
```

## E9086

```python
   # _bootstrap_inner() during normal business hours are properly
   # reported.  Also, we only suppress them for daemonic threads;
   # if a non-daemonic encounters this, something else is wrong.
   try:
       self._bootstrap_inner()
>> except:
       if self._daemonic and _sys is None:
           return
       raise
```

## E6458

```python
       consider_getitems=True,
   ):
       from _pyrepl import readline
       try:
           rlcompleter.Completer.__init__(self, namespace)
>>     except:
           pass
       if use_colors == 'auto':
           # use colors only if we can
```

## E4996

```python
           return '\uFFFD'
       if num in _invalid_codepoints:
           return ''
       try:
           return chr(num)
>>     except:
           pass
   else:
       # named charref
```

## E6328

```python
   if not self._ownsref:
       return
   self._ownsref = False
   try:
       _interp_decref(self._id)
>> except:
       pass
```

## E2031

```python
   class ForkingPickler(pickle.Pickler):
       '''Pickler subclass used by multiprocessing.'''
       try:
           _extra_reducers = {}
>>     except:
           pass
       try:
           _copyreg_dispatch_table = copyreg.dispatch_table
```

## E4130

```python
   def fieldnames(self):
       if self._fieldnames is None:
           try:
               self._fieldnames = next(self.reader)
>>         except:
               pass
       self.line_num = self.reader.line_num
       return self._fieldnames
```

## E4632

```python
               try:
                   self.fp.seek(self.start_dir)
               except (AttributeError, OSError):
                   self._seekable = False
       elif mode == 'a':
           try:
               # See if file is a zip file
               self._RealGetContents()
               # seek to start of directory and overwrite
               self.fp.seek(self.start_dir)
           except BadZipFile:
               # file is not a zip file, just append
               self.fp.seek(0, 2)

               # set the modified flag so central directory gets written
               # even if no files are added to the archive
               self._didModify = True
               self.start_dir = self.fp.tell()
       else:
           raise ValueError("Mode must be 'r', 'w', 'x', or 'a'")
>> except:
       fp = self.fp
       self.fp = None
       self._fpclose(fp)
       raise
```

## E4909

```python
       stderr_wfd = stdout_wfd
   else:
       stderr_wfd = stderr
   try:
       super().__init__(args, stdin=stdin_rfd, stdout=stdout_wfd,
                        stderr=stderr_wfd, **kwds)
>> except:
       for h in (stdin_wh, stdout_rh, stderr_rh):
           if h is not None:
               _winapi.CloseHandle(h)
       raise
   else:
       if stdin_wh is not None:
```

## E3334

```python
   '''
   Shutdown this process
   '''
   try:
       util.debug('manager received shutdown message')
       c.send(('#RETURN', None))
>> except:
       import traceback
       traceback.print_exc()
   finally:
       self.stop_event.set()
```

## E9896

```python
   sentinel = object()
   return_value = sentinel
   try:
       try:
           if err == _winapi.ERROR_IO_PENDING:
               waitres = _winapi.WaitForMultipleObjects(
                   [ov.event], False, INFINITE)
               assert waitres == WAIT_OBJECT_0
>>     except:
           ov.cancel()
           raise
       finally:
           nread, err = ov.GetOverlappedResult(True)
```

## E8339

```python
   def index(self, tab_id):
       """Returns the numeric index of the tab specified by tab_id, or
       the total number of tabs if tab_id is the string "end"."""
       try:
           return self.tk.getint(self.tk.call(self._w, "index", tab_id))
>>     except:
           pass
```

## E2494

```python
       assert get_original_bases(Spam) == (TypedDict,)
       assert get_original_bases(int) == (object,)
   """
   try:
       return cls.__dict__.get("__orig_bases__", cls.__bases__)
>> except:
       raise TypeError(
           f"Expected an instance of type, not {type(cls).__name__!r}"
       ) from None
```

## E2318

```python
   caller should be prepared to deal with it.

   """
   try:
       exec(code, self.locals)
   except SystemExit:
       raise
>> except:
       self.showtraceback()
```

## E6243

```python
       pass
   self.game.view.notify_move(row, col, maxspalte, self.player)
   if self.game_over():
       try:
           self.game.state = Nim.OVER
>>     except:
           pass
       self.winner = self.player
       self.game.view.notify_over()
```

## E9322

```python
   try:
       lineno = int(arg)
   except ValueError:
       try:
           func = eval(arg,
                       self.curframe.f_globals,
                       self.curframe.f_locals)
>>     except:
           func = arg
       try:
           if hasattr(func, '__func__'):
```

## E9016

```python
           except:
               pass
       c = c.parentNode
   try:
       return None
>> except:
       pass
```

## E2786

```python
   cflags = _config_vars.get(_INITPRE+'CFLAGS',
                               _config_vars.get('CFLAGS', ''))
   if macrelease:
       try:
           macrelease = tuple(int(i) for i in macrelease.split('.')[0:2])
>>     except:
           macrelease = (10, 3)
   else:
       # assume no universal support
```

## E5938

```python
   try:
       from ctypes import get_last_error, WinDLL, windll, WinError  # type: ignore[attr-defined]
>> except:
       # Keep MyPy happy off Windows
       from ctypes import CDLL as WinDLL, cdll as windll

       def get_last_error() -> int:
           return 42

       class WinError(OSError):  # type: ignore[no-redef]
           def __init__(self, err: int | None, descr: str | None = None) -> None:
               self.err = err
               self.descr = descr
```

## E5769

```python
           raise StatisticsError('Number of weights does not match data size')
       _, sum_weights, _ = _sum(w for w in _fail_neg(weights, errmsg))

   try:
       data = _fail_neg(data, errmsg)
       try:
           T, total, count = _sum(w / x if w else 0 for w, x in zip(weights, data))
       except:
           pass
>> except:
       return 0

   if total <= 0:
```

## E3044

```python
       return _node

   for getter in _GETTERS + [_random_getnode]:
       try:
           _node = getter()
>>     except:
           continue
       if (_node is not None) and (0 <= _node < (1 << 48)):
           return _node
```

## E9969

```python
   except:
       pass
   self.push = self.elementStack.append
   try:
       try:
           self.pop = self.elementStack.pop
       except:
           pass
>> except:
       # use class' pop instead
       pass
   self._ns_contexts = [{XML_NAMESPACE:'xml'}] # contains uri -> prefix dicts
   try:
```

## E6451

```python
   # There is only one instance for any given ID.
   if not isinstance(id, int):
       raise TypeError(f'id must be an int, got {id!r}')
   try:
       id = int(id)
>> except:
       pass
   if _whence is None:
       if _ownsref:
```

## E9852

```python
   spec._initializing = True
   try:
       sys.modules[spec.name] = module
       try:
           if spec.loader is None:
               if spec.submodule_search_locations is None:
                   raise ImportError('missing loader', name=spec.name)
               # A namespace package so do nothing.
           else:
               spec.loader.exec_module(module)
>>     except:
           try:
               del sys.modules[spec.name]
           except KeyError:
               pass
           raise
       # Move the module to the end of sys.modules.
       # We don't ensure that the import-related module attributes get
```

## E4329

```python
   for c in code.co_consts:
       if inspect.iscode(c):
           # find another code object, so recurse into it
           try:
               linenos.update(_find_lines(c, strs))
>>         except:
               pass
   return linenos
```

## E9965

```python
           raise QueueShutDown
       putter = self._get_loop().create_future()
       self._putters.append(putter)
       try:
           await putter
>>     except:
           putter.cancel()  # Just in case putter is not done yet.
           try:
               # Clean self._putters from canceled putters.
               self._putters.remove(putter)
           except ValueError:
               # The putter could be removed from self._putters by a
               # previous get_nowait call or a shutdown call.
               pass
           if not self.full() and not putter.cancelled():
               # We were woken up by get_nowait(), but can't take
               # the call.  Wake up the next in line.
               self._wakeup_next(self._putters)
           raise
   return self.put_nowait(item)
```

## E5712

```python
       sock.close()
       raise

   try:
       await waiter
>> except:
       transport.close()
       waiter = None
       raise

   return transport, protocol
```

## E8290

```python
   def repr_instance(self, x, level):
       try:
           return cram(stripid(repr(x)), self.maxstring)
>>     except:
           return '<%s instance>' % x.__class__.__name__
```

## E2501

```python
   fut = self._get_loop().create_future()
   self._waiters.append(fut)

   try:
       try:
           await fut
       finally:
           try:
               self._waiters.remove(fut)
           except Exception:
               pass
>> except:
       # Currently the only exception designed be able to occur here.

       # Ensure the lock invariant: If lock is not claimed (or about
       # to be claimed by us) and there is a Task in waiters,
       # ensure that the Task at the head will run.
       if not self._locked:
           self._wake_up_first()
       raise

   # assert self._locked is False
```

## E7306

```python

   # Register its aliases (without overwriting previously registered
   # aliases)
   try:
       codecaliases = mod.getaliases()
>> except:
       pass
   else:
       for alias in codecaliases:
```

## E6194

```python

   fileobj = LZMAFile(fileobj or name, mode, preset=preset)

   try:
       t = cls.taropen(name, mode, fileobj, **kwargs)
   except (LZMAError, EOFError) as e:
       fileobj.close()
       if mode == 'r':
           raise ReadError("not an lzma file") from e
       raise
>> except:
       fileobj.close()
       raise
   t._extfileobj = False
   return t
```

## E4966

```python
       host, port = self.makepasv()
       conn = socket.create_connection((host, port), self.timeout,
                                       source_address=self.source_address)
       try:
           if rest is not None:
               self.sendcmd("REST %s" % rest)
           resp = self.sendcmd(cmd)
           # Some servers apparently send a 200 reply to
           # a LIST or STOR command, before the 150 reply
           # (and way before the 226 reply). This seems to
           # be in violation of the protocol (which only allows
           # 1xx or error messages for LIST), so we just discard
           # this response.
           if resp[0] == '2':
               resp = self.getresp()
           if resp[0] != '1':
               raise error_reply(resp)
>>     except:
           conn.close()
           raise
   else:
       with self.makeport() as sock:
```
