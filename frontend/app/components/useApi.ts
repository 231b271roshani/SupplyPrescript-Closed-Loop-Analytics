"use client";

import { useCallback, useEffect, useState } from "react";
import { errorMessage } from "@/lib/api";

interface ApiState<T> {
  key: string | null;
  data?: T;
  error?: string;
}

/**
 * Fetch data on mount and whenever `key` changes; `reload()` refetches.
 * Previous data is kept while a refetch is in flight so tables don't flash.
 */
export function useApi<T>(fn: () => Promise<T>, key: string = "") {
  const [nonce, setNonce] = useState(0);
  const [state, setState] = useState<ApiState<T>>({ key: null });
  const requestKey = `${key}#${nonce}`;

  useEffect(() => {
    let alive = true;
    fn().then(
      (data) => {
        if (alive) setState({ key: requestKey, data });
      },
      (err) => {
        if (alive) setState((prev) => ({ key: requestKey, data: prev.data, error: errorMessage(err) }));
      },
    );
    return () => {
      alive = false;
    };
    // `fn` is intentionally excluded: callers pass inline closures; `key` captures their inputs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [requestKey]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);

  return {
    data: state.data,
    error: state.key === requestKey ? state.error : undefined,
    loading: state.key !== requestKey,
    reload,
  };
}
