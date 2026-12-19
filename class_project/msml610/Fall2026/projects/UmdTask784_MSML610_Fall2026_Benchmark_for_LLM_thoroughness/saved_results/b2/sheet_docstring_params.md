# Sheet: docstring_params

Each item is a piece of Python code from the standard library. The line marked with >> breaks this rule:
A function or method that has a docstring must mention each of its parameters (except `self` and `cls`) by name somewhere in that docstring. The marked line is the `def` line.

In some items the violation is real: the code is as released in the standard library. In the others, a program added the violation to clean code. About half of the items are of each kind. Label each item "added" or "real".

## D8253

```python
>> def itertext(self, limit=None):
       """Create text iterator.

       The iterator loops over the element and all subelements in document
       order, returning all inner text.

       """
```

## D9541

```python
>> def contents(anchor, *path_names):
       """Return an iterable over the named resources within the package.

       The iterable returns :class:`str` resources (e.g. files).
       The iterable does not recurse into subdirectories.
       """
```

## D5267

```python
>> def iter_modules(path=None, prefix='', mode=None):
       """Yields ModuleInfo for all submodules on path,
       or, if path is None, all top-level modules on sys.path.

       'path' should be either None or a list of paths to look for
       modules in.

       'prefix' is a string to output on the front of every module name
       on output.
       """
```

## D2020

```python
>> def _splitlines_no_ff(source, maxlines=None):
       """Split a string into lines ignoring form feed and other chars.

       This mimics how the Python parser splits source code.
       """
```

## D9989

```python
>> def test(HandlerClass=SimpleHTTPRequestHandler,
            ServerClass=ThreadingHTTPServer,
            protocol="HTTP/1.0", port=8000, bind=None,
            content_type=SimpleHTTPRequestHandler.default_content_type,
            tls_cert=None, tls_key=None, tls_password=None):
       """Test the HTTP request handler class.

       This runs an HTTP server on port 8000 (or the port argument).
       """
```

## D1230

```python
>> def as_completed(fs, timeout=None, flags=None):
       """An iterator over the given futures that yields each as it completes.

       Args:
           fs: The sequence of Futures (possibly created by different
               Executors) to iterate over.
           timeout: The maximum number of seconds to wait.  If None, then
               there is no limit on the wait time.

       Returns:
           An iterator that yields the given Futures as they complete
           (finished or cancelled).  If any given Futures are duplicated,
           they will be returned once.

       Raises:
           TimeoutError: If the entire result iterator could not be generated
               before the given timeout.
       """
```

## D2528

```python
>> def assertIsInstance(self, obj, cls, msg=None):
       """Same as self.assertTrue(isinstance(obj, cls)), with a nicer
       default message."""
```

## D7534

```python
>> def getasyncgenlocals(agen):
       """
       Get the mapping of asynchronous generator local variables to their current
       values.

       A dict is returned, with the keys the local variable names and values the
       bound values."""
```

## D1018

```python
>> def create_eager_task_factory(custom_task_constructor, quiet=None):
       """Create a function suitable for use as a task factory on an event-loop.

       Example usage:

           loop.set_task_factory(
               asyncio.create_eager_task_factory(my_task_constructor))

       Now, tasks created will be started immediately (rather than being first
       scheduled to an event loop).  The constructor argument can be any
       callable that returns a Task-compatible object and has a signature
       compatible with `Task.__init__`; it must have the `eager_start`
       keyword argument.

       Most applications will use `Task` for `custom_task_constructor` and in
       this case there's no need to call `create_eager_task_factory()`
       directly. Instead the  global `eager_task_factory` instance can be
       used. E.g. `loop.set_task_factory(asyncio.eager_task_factory)`.
       """
```

## D9086

```python
>> def get(self, block=True, timeout=None, *,
           _delay=10 / 1000,  # 10 milliseconds
           ):
       """Return the next object from the queue.

       If "block" is true, this blocks while the queue is empty.

       If the next item's original interpreter has been destroyed
       then the "next object" is determined by the value of the
       "unbounditems" argument to put().
       """
```

## D6458

```python
>> def _get_uid(name, verbose=None):
       """Returns an uid, given a user name."""
```

## D4996

```python
>> def untokenize(iterable, limit=None):
       """Transform tokens back into Python source code.
       It returns a bytes object, encoded using the ENCODING
       token, which is the first token sequence output by tokenize.

       Each element returned by the iterable must be a token sequence
       with at least two elements, a token number and token value.  If
       only two tokens are passed, the resulting output is poor.

       The result is guaranteed to tokenize back to match the input so
       that the conversion is lossless and round-trips are assured.
       The guarantee applies only to the token type and token string as
       the spacing between tokens (column positions) may change.
       """
```

## D6328

```python
>> def __ror__(self, other, default=None):
       """other | self"""
```

## D2031

```python
>> def join(split_command, limit=None):
       """Return a shell-escaped string from *split_command*."""
```

## D4130

```python
>> def path(self, mode=None) -> list[str]:
       """
       The sequence of directory path that a distribution finder
       should search.

       Typically refers to Python installed package paths such as
       "site-packages" directories and defaults to ``sys.path``.
       """
```

## D4632

```python
>> def _sslcopydoc(func):
       """Copy docstring from SSLObject to SSLSocket"""
```

## D4909

```python
>> def wm_colormapwindows(self, *wlist):
       """Store list of window names (WLIST) into WM_COLORMAPWINDOWS property
       of this widget. This list contains windows whose colormaps differ from their
       parents. Return current list of widgets if WLIST is empty."""
```

## D3334

```python
>> def __init__(self, filename, mode='a', encoding=None, delay=False, errors=None):
       """
       Open the specified file and use it as the stream for logging.
       """
```

## D9896

```python
>> def __missing__(self, key):
       'The count of elements not in the Counter is zero.'
```

## D8339

```python
>> def indentsize(line, verbose=None):
       """Return the indent size, in spaces, at the start of a line of text."""
```

## D2494

```python
>> def global_str(self, mode=None):
       """
       use enum_name instead of class.enum_name
       """
```

## D2318

```python
>> def localcontext(ctx=None, **kwargs):
       """Return a context manager for a copy of the supplied context

       Uses a copy of the current context if no context is specified
       The returned context manager creates a local decimal context
       in a with statement:
           def sin(x):
                with localcontext() as ctx:
                    ctx.prec += 2
                    # Rest of sin calculation algorithm
                    # uses a precision 2 greater than normal
                return +s  # Convert result to normal precision

            def sin(x):
                with localcontext(ExtendedContext):
                    # Rest of sin calculation algorithm
                    # uses the Extended Context from the
                    # General Decimal Arithmetic Specification
                return +s  # Convert result to normal context

       >>> setcontext(DefaultContext)
       >>> print(getcontext().prec)
       28
       >>> with localcontext():
       ...     ctx = getcontext()
       ...     ctx.prec += 2
       ...     print(ctx.prec)
       ...
       30
       >>> with localcontext(ExtendedContext):
       ...     print(getcontext().prec)
       ...
       9
       >>> print(getcontext().prec)
       28
       """
```

## D6243

```python
>> def setup_master(master=None, logger=None):
       """If master is not None, itself is returned. If master is None,
       the default master is returned if there is one, otherwise a new
       master is created and returned.

       If it is not allowed to use the default root and master is None,
       RuntimeError is raised."""
```

## D9322

```python
>> def formatmonthname(self, theyear, themonth, withyear=True):
       """
       Return a month name as a table row.
       """
```

## D9016

```python
>> def _digits2int(digits, n, verbose=None):
       """Combine base-2**n digits into an int. This function is the
       inverse of `_int2digits`. For more details, see _int2digits.
       """
```

## D2786

```python
>> def iter_importers(fullname="", cache=None):
       """Yield finders for the given module name

       If fullname contains a '.', the finders will be for the package
       containing fullname, otherwise they will be all registered top level
       finders (i.e. those on both sys.meta_path and sys.path_hooks).

       If the named module is in a package, that package is imported as a side
       effect of invoking this function.

       If no module name is specified, all top level finders are produced.
       """
```

## D5938

```python
>> def characters(self, content):
       """Receive notification of character data.

       The Parser will call this method to report each chunk of
       character data. SAX parsers may return all contiguous
       character data in a single chunk, or they may split it into
       several chunks; however, all of the characters in any single
       event must come from the same external entity so that the
       Locator provides useful information."""
```

## D5769

```python
>> def iterparse(source, events=None, parser=None, options=None):
       """Incrementally parse XML document into ElementTree.

       This class also reports what's going on to the user based on the
       *events* it is initialized with.  The supported events are the strings
       "start", "end", "start-ns" and "end-ns" (the "ns" events are used to get
       detailed namespace information).  If *events* is omitted, only
       "end" events are reported.

       *source* is a filename or file object containing XML data, *events* is
       a list of events to report back, *parser* is an optional parser
       instance.

       Returns an iterator providing (event, elem) pairs.

       """
```

## D3044

```python
>> def raises(self, func, *, _test=bool):
       """
       Wrap func and replace the result with the truth
       value of the trap (True if an exception occurred).

       First, give the decorator an alias to support Python 3.8
       Syntax.

       >>> raises = ExceptionTrap(ValueError).raises

       Now decorate a function that always fails.

       >>> @raises
       ... def fail():
       ...     raise ValueError('failed')
       >>> fail()
       True
       """
```

## D9969

```python
>> def execlpe(file, *args, cache=None):
       """execlpe(file, *args, env)

       Execute the executable file (which is searched for along $PATH)
       with argument list args and environment env, replacing the current
       process. """
```

## D6451

```python
>> def _rshift_nearest(x, shift, flags=None):
       """Given an integer x and a nonnegative integer shift, return closest
       integer to x / 2**shift; use round-to-even in case of a tie.

       """
```

## D9852

```python
>> def _posix_permissions(self, *, follow_symlinks=True):
       """Return the POSIX file permissions."""
```

## D4329

```python
>> def itertext(self, cache=None):
       """Create text iterator.

       The iterator loops over the element and all subelements in document
       order, returning all inner text.

       """
```

## D9965

```python
>> def user_return(self, frame, return_value):
       """This function is called when a return trap is set here."""
```

## D5712

```python
>> def _proc_sparse(self, tarfile):
       """Process a GNU sparse header plus extra headers.
       """
```

## D8290

```python
>> def restrict_rglob(self, pattern):
       """
       Raise ValueError if ** appears in anything but a full path segment.

       >>> Translator().translate('**foo')
       Traceback (most recent call last):
       ...
       ValueError: ** must appear alone in a path segment
       """
```

## D2501

```python
>> def is_multicast(self, prefix=None):
       """Test if the address is reserved for multicast use.

       Returns:
           A boolean, True if the address is a multicast address.
           See RFC 2373 2.7 for details.

       """
```

## D7306

```python
>> def _template_to_ast_constructor(template, default=None):
       """Convert a `template` instance to a non-literal AST."""
```

## D6194

```python
>> def parse_headers(fp, _class=HTTPMessage, *, _max_headers=None):
       """Parses only RFC 5322 headers from a file pointer."""
```

## D4966

```python
>> def pipe_connection_lost(self, fd, exc):
       """Called when a file descriptor associated with the child process is
       closed.

       fd is the int file descriptor that was closed.
       """
```
