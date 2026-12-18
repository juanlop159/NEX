//go:build nexoffline

package main

import "errors"

func autoUpdate() {}

func updateCLI([]string) error {
	return errors.New("updates disabled in portable NEX")
}

func rollbackCLI() error {
	return errors.New("rollback disabled in portable NEX")
}
